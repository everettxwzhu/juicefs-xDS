/*
 * JuiceFS, Copyright 2026 Juicedata, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package chunk

import (
	"context"
	"errors"
	"fmt"
	"io"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/juicedata/juicefs/pkg/xdsclient"
)

var (
	errXDSNotSupported = errors.New("xds cache does not support staging")
	errXDSCacheFull    = errors.New("xds cache is full")
)

const (
	defaultXDSIOUTimeout = 30 * time.Second
	defaultXDSCPUPoolCap = 16
	defaultXDSPrealloc   = 4
)

// xdsTransport abstracts *xdsclient.Client so xdsCache can be unit-tested without NVMe/GPU hardware.
type xdsTransport interface {
	Meta() xdsclient.Metadata
	DirectEnabled() bool
	Faulted() error
	FaultCh() <-chan struct{}
	HasUncompletedDMA() bool
	Close() error
	RegisterDeviceBuffer(devPtr uintptr, size uint64) (uint64, error)
	UnregisterDeviceBuffer(bufRef uint64) error
	AllocCPUBuffer(size uint64) (*xdsclient.CPUBuffer, error)
	FreeCPUBuffer(buf *xdsclient.CPUBuffer) error
	GetBlob(timeout time.Duration) (uintptr, error)
	ReleaseBlob(handle uintptr) error
	ExecOps(ops []xdsclient.IOOp, timeout time.Duration) error
}

// xdsCPUBuf wraps a pooled xDS shared hugepage buffer with reference counting and DMA quarantine.
// Ref-counting binds pool return and Close() unmapping to the real last user (including timed-out
// background storage downloads), preventing buffer-reuse corruption and munmap-while-in-use crashes.
type xdsCPUBuf struct {
	buf         *xdsclient.CPUBuffer
	cache       *xdsCache
	refs        atomic.Int32
	quarantined atomic.Bool
}

func (b *xdsCPUBuf) acquire() {
	b.refs.Add(1)
}

func (b *xdsCPUBuf) quarantine() {
	b.quarantined.Store(true)
}

func (b *xdsCPUBuf) release() {
	if b == nil {
		return
	}
	if b.refs.Add(-1) != 0 {
		return
	}
	if !b.quarantined.Load() && !b.cache.closed.Load() {
		b.cache.cpuPool <- b
	}
	b.cache.cpuWG.Done()
}

// xdsEntry tracks one JuiceFS block stored in an aligned xDS blob slot.
// Intrusive doubly-linked pointers maintain O(1) LRU order with zero per-entry heap wrapper.
type xdsEntry struct {
	key        string
	slot       uint32
	blobHandle uintptr
	blobOff    uint64
	size       uint32 // exact JuiceFS block length (<= BlockSize)
	pins       int32  // active in-flight DMA/CPU readers holding this slot
	evicted    bool
	prev, next *xdsEntry
}

type xdsLoadCall struct {
	done      chan struct{}
	completed bool
	waiters   int32
	entry     *xdsEntry
	err       error
}

// xdsCache implements CacheManager and direct NVMe-to-VRAM caching on top of xds_service.
//
// Strict global resource acquisition order (deadlock-free DAG):
//
//  1. cachedStore.currentDownload (outermost, storage download paths only)
//  2. xdsCache slot / entry pin   (acquireSlot / pin)
//  3. xdsCache.stagingMu          (unaligned staging/RMW paths only)
//  4. xdsCache CPU buffer         (acquireCPUBuf — leaf resource, never waits for 1..3)
type xdsCache struct {
	client      xdsTransport
	serviceName string
	ioUnit      uint64
	blobSize    uint64
	slotSize    uint64
	slotsPerBlb uint32
	maxBlobs    int
	maxItems    int64
	eviction    string
	ioTimeout   time.Duration
	metrics     *cacheManagerMetrics

	// Reserved slots allocated at startup for hardware-agnostic zero-fill and unaligned RMW.
	zeroBlob    uintptr
	zeroOff     uint64
	stagingBlob uintptr
	stagingOff  uint64
	stagingMu   sync.Mutex

	// Reusable pool of xDS shared hugepage CPU buffers (zero-copy DMA with xds_service).
	cpuPool    chan *xdsCPUBuf
	cpuMu      sync.Mutex
	cpuAll     []*xdsCPUBuf
	cpuPoolCap int
	closeMu    sync.RWMutex
	closeCh    chan struct{}
	cpuWG      sync.WaitGroup

	mu        sync.Mutex
	cond      *sync.Cond
	closed    atomic.Bool
	growing   bool
	blobs     []uintptr
	freeSlots []uint32
	entries   map[string]*xdsEntry
	loading   map[string]*xdsLoadCall
	lruHead   *xdsEntry
	lruTail   *xdsEntry
	used      int64
}

func alignUpU64(v, align uint64) uint64 {
	return (v + align - 1) &^ (align - 1)
}

func alignDownU64(v, align uint64) uint64 {
	return v &^ (align - 1)
}

func newXDSCache(config *Config, metrics *cacheManagerMetrics) (*xdsCache, error) {
	cli, err := xdsclient.Connect(xdsclient.Config{
		ServiceName: config.XDSService,
		Rank:        config.XDSRank,
		WorldSize:   config.XDSWorldSize,
		QueueDepth:  config.XDSQueueDepth,
	})
	if err != nil {
		return nil, err
	}
	xc, err := newXDSCacheWithTransport(cli, config, metrics)
	if err != nil {
		_ = cli.Close()
		return nil, err
	}
	return xc, nil
}

func newXDSCacheWithTransport(client xdsTransport, config *Config, metrics *cacheManagerMetrics) (*xdsCache, error) {
	meta := client.Meta()
	if meta.IOUnitSize == 0 || meta.IOUnitSize&(meta.IOUnitSize-1) != 0 {
		return nil, fmt.Errorf("xds: invalid io_unit_size %d", meta.IOUnitSize)
	}
	slotSize := alignUpU64(uint64(config.BlockSize), meta.IOUnitSize)
	if meta.BlobSizeBytes < slotSize {
		return nil, fmt.Errorf("xds: blob_size_bytes (%d) must be >= aligned block_size (%d)", meta.BlobSizeBytes, slotSize)
	}
	slotsPerBlob := uint32(meta.BlobSizeBytes / slotSize)
	serviceBlobs := int(meta.CapacityBytes / meta.BlobSizeBytes)
	if serviceBlobs == 0 {
		return nil, fmt.Errorf("xds: service reports zero blob capacity")
	}
	maxBlobs := serviceBlobs
	if config.CacheSize > 0 {
		wantBlobs := int((config.CacheSize + meta.BlobSizeBytes - 1) / meta.BlobSizeBytes)
		if wantBlobs < 1 {
			wantBlobs = 1
		}
		if wantBlobs < maxBlobs {
			maxBlobs = wantBlobs
		}
	}
	if uint64(maxBlobs)*uint64(slotsPerBlob) < 3 {
		return nil, fmt.Errorf("xds: need at least 3 slots (have %d blobs * %d slots/blob)", maxBlobs, slotsPerBlob)
	}

	timeout := config.GetTimeout
	if timeout <= 0 {
		timeout = defaultXDSIOUTimeout
	}
	poolCap := defaultXDSCPUPoolCap
	if config.MaxDownload > 0 && config.MaxDownload < poolCap {
		poolCap = config.MaxDownload
	}
	if poolCap < 2 {
		poolCap = 2
	}

	c := &xdsCache{
		client:      client,
		serviceName: config.XDSService,
		ioUnit:      meta.IOUnitSize,
		blobSize:    meta.BlobSizeBytes,
		slotSize:    slotSize,
		slotsPerBlb: slotsPerBlob,
		maxBlobs:    maxBlobs,
		maxItems:    config.CacheItems,
		eviction:    config.CacheEviction,
		ioTimeout:   timeout,
		metrics:     metrics,
		cpuPool:     make(chan *xdsCPUBuf, poolCap),
		cpuPoolCap:  poolCap,
		closeCh:     make(chan struct{}),
		entries:     make(map[string]*xdsEntry, 1024),
		loading:     make(map[string]*xdsLoadCall),
	}
	c.cond = sync.NewCond(&c.mu)

	if err := c.initReservedSlots(); err != nil {
		_ = c.closeResources(false)
		return nil, err
	}
	if fch := client.FaultCh(); fch != nil {
		go func() {
			select {
			case <-fch:
				c.mu.Lock()
				c.cond.Broadcast()
				c.mu.Unlock()
			case <-c.closeCh:
			}
		}()
	}
	return c, nil
}

// initReservedSlots leases an initial bounded batch of blobs, pre-allocates initial CPU buffers
// to avoid mid-pipeline control stalls, and initializes the zero-fill and staging slots.
func (c *xdsCache) initReservedSlots() error {
	leaseBlob := func() error {
		h, err := c.client.GetBlob(c.ioTimeout)
		if err != nil {
			return err
		}
		blobIdx := uint32(len(c.blobs))
		c.blobs = append(c.blobs, h)
		base := blobIdx * c.slotsPerBlb
		for i := uint32(0); i < c.slotsPerBlb; i++ {
			c.freeSlots = append(c.freeSlots, base+i)
		}
		return nil
	}

	initBlobs := min(c.maxBlobs, defaultXDSPrealloc)
	for len(c.freeSlots) < 2 || len(c.blobs) < initBlobs {
		if len(c.blobs) >= c.maxBlobs {
			break
		}
		if err := leaseBlob(); err != nil {
			if len(c.freeSlots) >= 2 {
				break
			}
			return err
		}
	}
	if len(c.freeSlots) < 2 {
		return fmt.Errorf("xds: unable to reserve zero/staging slots")
	}

	zeroSlot := c.freeSlots[0]
	stagingSlot := c.freeSlots[1]
	c.freeSlots = c.freeSlots[2:]
	c.zeroBlob, c.zeroOff = c.slotLocationLocked(zeroSlot)
	c.stagingBlob, c.stagingOff = c.slotLocationLocked(stagingSlot)

	// Pre-allocate bounded CPU buffers so early concurrent fills avoid control-plane allocations.
	initCPUs := min(c.cpuPoolCap, defaultXDSPrealloc)
	for i := 0; i < initCPUs; i++ {
		raw, err := c.client.AllocCPUBuffer(c.slotSize)
		if err != nil {
			if len(c.cpuAll) > 0 {
				break
			}
			return err
		}
		b := &xdsCPUBuf{buf: raw, cache: c}
		c.cpuAll = append(c.cpuAll, b)
		c.cpuPool <- b
	}

	// Populate zeroSlot once with zeros so sparse holes can be zero-filled purely via xDS DMA.
	cbuf, err := c.acquireCPUBuf(context.Background())
	if err != nil {
		return err
	}
	defer cbuf.release()
	clear(cbuf.buf.Data)
	return c.client.ExecOps([]xdsclient.IOOp{{
		Kind:         xdsclient.OpWrite,
		BlobHandle:   c.zeroBlob,
		BlobOffset:   c.zeroOff,
		BufferRef:    cbuf.buf.Ref,
		BufferOffset: 0,
		Size:         c.slotSize,
	}}, c.ioTimeout)
}

func (c *xdsCache) slotLocationLocked(slot uint32) (uintptr, uint64) {
	blobIdx := slot / c.slotsPerBlb
	inBlob := slot % c.slotsPerBlb
	return c.blobs[blobIdx], uint64(inBlob) * c.slotSize
}

func (c *xdsCache) acquireCPUBuf(ctx context.Context) (*xdsCPUBuf, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := c.client.Faulted(); err != nil {
		return nil, err
	}
	c.closeMu.RLock()
	if c.closed.Load() {
		c.closeMu.RUnlock()
		return nil, xdsclient.ErrClosed
	}
	c.cpuWG.Add(1)
	c.closeMu.RUnlock()

	select {
	case b := <-c.cpuPool:
		b.refs.Store(1)
		return b, nil
	default:
	}

	c.cpuMu.Lock()
	if !c.closed.Load() && len(c.cpuAll) < c.cpuPoolCap {
		raw, err := c.client.AllocCPUBuffer(c.slotSize)
		if err != nil {
			c.cpuMu.Unlock()
			c.cpuWG.Done()
			return nil, err
		}
		b := &xdsCPUBuf{buf: raw, cache: c}
		b.refs.Store(1)
		c.cpuAll = append(c.cpuAll, b)
		c.cpuMu.Unlock()
		return b, nil
	}
	c.cpuMu.Unlock()

	select {
	case b := <-c.cpuPool:
		b.refs.Store(1)
		return b, nil
	case <-c.client.FaultCh():
		c.cpuWG.Done()
		if err := c.client.Faulted(); err != nil {
			return nil, err
		}
		return nil, xdsclient.ErrTimeout
	case <-c.closeCh:
		c.cpuWG.Done()
		return nil, xdsclient.ErrClosed
	case <-ctx.Done():
		c.cpuWG.Done()
		return nil, ctx.Err()
	}
}

func (c *xdsCache) close() error {
	return c.closeResources(true)
}

func (c *xdsCache) closeResources(closeClient bool) error {
	c.closeMu.Lock()
	if !c.closed.CompareAndSwap(false, true) {
		c.closeMu.Unlock()
		return nil
	}
	close(c.closeCh)
	c.closeMu.Unlock()

	c.mu.Lock()
	c.cond.Broadcast()
	blobs := c.blobs
	c.blobs = nil
	c.freeSlots = nil
	c.entries = nil
	c.lruHead = nil
	c.lruTail = nil
	c.used = 0
	c.mu.Unlock()

	// Wait for all active CPU buffer users (including timed-out background downloads,
	// staging copies, and CPU block reads) to finish before unmapping shared CPU buffers.
	c.cpuWG.Wait()

	c.cpuMu.Lock()
	cpuBufs := c.cpuAll
	c.cpuAll = nil
	c.cpuMu.Unlock()

	for _, b := range cpuBufs {
		if b.quarantined.Load() {
			continue
		}
		_ = c.client.FreeCPUBuffer(b.buf)
	}
	for _, h := range blobs {
		_ = c.client.ReleaseBlob(h)
	}
	if closeClient {
		return c.client.Close()
	}
	return nil
}

// --- Intrusive LRU helpers (caller must hold c.mu) ---

func (c *xdsCache) lruPushFrontLocked(e *xdsEntry) {
	e.prev = nil
	e.next = c.lruHead
	if c.lruHead != nil {
		c.lruHead.prev = e
	} else {
		c.lruTail = e
	}
	c.lruHead = e
}

func (c *xdsCache) lruRemoveLocked(e *xdsEntry) {
	if e.prev != nil {
		e.prev.next = e.next
	} else {
		c.lruHead = e.next
	}
	if e.next != nil {
		e.next.prev = e.prev
	} else {
		c.lruTail = e.prev
	}
	e.prev = nil
	e.next = nil
}

func (c *xdsCache) lruTouchLocked(e *xdsEntry) {
	if c.lruHead == e {
		return
	}
	c.lruRemoveLocked(e)
	c.lruPushFrontLocked(e)
}

// --- Pinning & Slot Allocation ---

// pin looks up key and increments its pin count so it cannot be evicted while DMA is in flight.
func (c *xdsCache) pin(key string) *xdsEntry {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed.Load() {
		return nil
	}
	e := c.entries[key]
	if e == nil {
		return nil
	}
	e.pins++
	c.lruTouchLocked(e)
	return e
}

func (c *xdsCache) unpin(e *xdsEntry) {
	if e == nil {
		return
	}
	c.mu.Lock()
	e.pins--
	if e.pins == 0 {
		if e.evicted && !c.closed.Load() {
			c.freeSlots = append(c.freeSlots, e.slot)
		}
		c.cond.Signal()
	}
	c.mu.Unlock()
}

func (c *xdsCache) unpinAll(entries []*xdsEntry) {
	if len(entries) == 0 {
		return
	}
	c.mu.Lock()
	woke := false
	for _, e := range entries {
		if e == nil {
			continue
		}
		e.pins--
		if e.pins == 0 {
			if e.evicted && !c.closed.Load() {
				c.freeSlots = append(c.freeSlots, e.slot)
			}
			woke = true
		}
	}
	if woke {
		c.cond.Broadcast()
	}
	c.mu.Unlock()
}

// acquireSlot returns an unused slot from freeSlots, leasing a new xDS blob if below maxBlobs,
// or evicting an unpinned LRU victim. Waits cancelably via ctx if all slots are currently pinned.
func (c *xdsCache) acquireSlot(ctx context.Context) (uint32, uintptr, uint64, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if ctx.Done() != nil {
		stop := context.AfterFunc(ctx, func() {
			c.mu.Lock()
			c.cond.Broadcast()
			c.mu.Unlock()
		})
		defer stop()
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	for {
		if c.closed.Load() {
			return 0, 0, 0, xdsclient.ErrClosed
		}
		if err := ctx.Err(); err != nil {
			return 0, 0, 0, err
		}
		if err := c.client.Faulted(); err != nil {
			return 0, 0, 0, err
		}
		if c.maxItems > 0 && int64(len(c.entries)) >= c.maxItems {
			if c.eviction == EvictionNone {
				return 0, 0, 0, errXDSCacheFull
			}
			if slot, bh, bo, ok := c.evictOneLocked(); ok {
				return slot, bh, bo, nil
			}
			c.cond.Wait()
			continue
		}
		if n := len(c.freeSlots); n > 0 {
			slot := c.freeSlots[n-1]
			c.freeSlots = c.freeSlots[:n-1]
			bh, bo := c.slotLocationLocked(slot)
			return slot, bh, bo, nil
		}
		if len(c.blobs) < c.maxBlobs {
			if c.growing {
				c.cond.Wait()
				continue
			}
			c.growing = true
			c.mu.Unlock()
			h, err := c.client.GetBlob(c.ioTimeout)
			c.mu.Lock()
			c.growing = false
			if err != nil {
				c.cond.Broadcast()
				return 0, 0, 0, err
			}
			if c.closed.Load() || len(c.blobs) >= c.maxBlobs {
				c.cond.Broadcast()
				c.mu.Unlock()
				_ = c.client.ReleaseBlob(h)
				c.mu.Lock()
				continue
			}
			blobIdx := uint32(len(c.blobs))
			c.blobs = append(c.blobs, h)
			base := blobIdx * c.slotsPerBlb
			for i := uint32(0); i < c.slotsPerBlb; i++ {
				c.freeSlots = append(c.freeSlots, base+i)
			}
			c.cond.Broadcast()
			continue
		}
		if c.eviction == EvictionNone {
			return 0, 0, 0, errXDSCacheFull
		}
		if slot, bh, bo, ok := c.evictOneLocked(); ok {
			return slot, bh, bo, nil
		}
		// All cached slots are currently pinned by in-flight DMA/CPU reads; wait for one to unpin.
		c.cond.Wait()
	}
}

func (c *xdsCache) evictOneLocked() (uint32, uintptr, uint64, bool) {
	for e := c.lruTail; e != nil; e = e.prev {
		if e.pins > 0 {
			continue
		}
		delete(c.entries, e.key)
		c.lruRemoveLocked(e)
		c.used -= int64(e.size)
		e.evicted = true
		if c.metrics != nil {
			c.metrics.cacheEvicts.Add(1)
		}
		return e.slot, e.blobHandle, e.blobOff, true
	}
	return 0, 0, 0, false
}

// populateAndPin loads a missing block directly into a pooled xDS hugepage CPU buffer via fillFn,
// writes it into an xDS NVMe slot, publishes it to the cache, and returns the entry already pinned.
// Acquires Slot BEFORE CPUBuf (global rank 2 -> 4) so misses can never deadlock with CPU hit reads.
func (c *xdsCache) populateAndPin(ctx context.Context, key string, blockSize int, fillFn func(ctx context.Context, cbuf *xdsCPUBuf) error) (*xdsEntry, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if uint64(blockSize) > c.slotSize {
		return nil, fmt.Errorf("xds: block %s size %d exceeds slot size %d", key, blockSize, c.slotSize)
	}

	c.mu.Lock()
	if c.closed.Load() {
		c.mu.Unlock()
		return nil, xdsclient.ErrClosed
	}
	if e := c.entries[key]; e != nil {
		e.pins++
		c.lruTouchLocked(e)
		c.mu.Unlock()
		return e, nil
	}
	if call := c.loading[key]; call != nil {
		call.waiters++
		c.mu.Unlock()
		select {
		case <-call.done:
			return call.entry, call.err
		case <-ctx.Done():
			c.mu.Lock()
			if call.completed {
				e := call.entry
				c.mu.Unlock()
				if e != nil {
					c.unpin(e)
				}
			} else {
				call.waiters--
				c.mu.Unlock()
			}
			return nil, ctx.Err()
		}
	}
	call := &xdsLoadCall{done: make(chan struct{})}
	c.loading[key] = call
	c.mu.Unlock()

	var (
		slot           uint32
		blobHandle     uintptr
		blobOff        uint64
		slotAllocated  bool
		quarantineSlot bool
		err            error
	)

	// Acquire cache slot BEFORE CPU buffer to uphold the global Slot -> CPUBuf order.
	slot, blobHandle, blobOff, err = c.acquireSlot(ctx)
	if err == nil {
		slotAllocated = true
		var cbuf *xdsCPUBuf
		cbuf, err = c.acquireCPUBuf(ctx)
		if err == nil {
			defer cbuf.release()
			err = fillFn(ctx, cbuf)
			if err == nil {
				alignedLen := alignUpU64(uint64(blockSize), c.ioUnit)
				if alignedLen > uint64(blockSize) {
					clear(cbuf.buf.Data[blockSize:alignedLen])
				}
				err = c.client.ExecOps([]xdsclient.IOOp{{
					Kind:         xdsclient.OpWrite,
					BlobHandle:   blobHandle,
					BlobOffset:   blobOff,
					BufferRef:    cbuf.buf.Ref,
					BufferOffset: 0,
					Size:         alignedLen,
				}}, c.ioTimeout)
				if err != nil && c.client.HasUncompletedDMA() {
					cbuf.quarantine()
					quarantineSlot = true
				}
			}
		}
	}

	c.mu.Lock()
	delete(c.loading, key)
	call.completed = true
	if err == nil && !c.closed.Load() {
		e := &xdsEntry{
			key:        key,
			slot:       slot,
			blobHandle: blobHandle,
			blobOff:    blobOff,
			size:       uint32(blockSize),
			pins:       1 + call.waiters,
		}
		c.entries[key] = e
		c.lruPushFrontLocked(e)
		c.used += int64(blockSize)
		if c.metrics != nil {
			c.metrics.cacheWrites.Add(1)
			c.metrics.cacheWriteBytes.Add(float64(blockSize))
		}
		call.entry = e
	} else {
		if err == nil {
			err = xdsclient.ErrClosed
		}
		if slotAllocated && !quarantineSlot && !c.closed.Load() {
			c.freeSlots = append(c.freeSlots, slot)
			c.cond.Signal()
		}
		call.err = err
	}
	c.mu.Unlock()
	close(call.done)
	return call.entry, call.err
}

// --- Device buffer & hardware-agnostic staging helpers ---

func (c *xdsCache) registerDeviceBuffer(devPtr uintptr, size uint64) (*DeviceBuffer, error) {
	if c.closed.Load() {
		return nil, xdsclient.ErrClosed
	}
	if !c.client.DirectEnabled() {
		return nil, syscall.ENOTSUP
	}
	ref, err := c.client.RegisterDeviceBuffer(devPtr, size)
	if err != nil {
		return nil, err
	}
	return &DeviceBuffer{Ref: ref, Ptr: devPtr, Size: size, owner: c}, nil
}

func (c *xdsCache) unregisterDeviceBuffer(buf *DeviceBuffer) error {
	if buf == nil || buf.Ref == 0 || buf.owner != c {
		return syscall.EINVAL
	}
	err := c.client.UnregisterDeviceBuffer(buf.Ref)
	if err == nil {
		buf.Ref = 0
		buf.owner = nil
	}
	return err
}

// writeDeviceAlignedViaStaging transfers arbitrary aligned data to device memory using
// xDS CPU hugepage buffer -> staging NVMe slot -> P2P DMA to device (100% vendor-agnostic).
func (c *xdsCache) writeDeviceAlignedViaStaging(ctx context.Context, dst *DeviceBuffer, dstOff uint64, data []byte) error {
	if len(data) == 0 {
		return nil
	}
	if dstOff%c.ioUnit != 0 || uint64(len(data))%c.ioUnit != 0 {
		return syscall.EINVAL
	}
	c.stagingMu.Lock()
	defer c.stagingMu.Unlock()

	cbuf, err := c.acquireCPUBuf(ctx)
	if err != nil {
		return err
	}
	defer cbuf.release()

	for off := uint64(0); off < uint64(len(data)); {
		n := uint64(len(data)) - off
		if n > c.slotSize {
			n = c.slotSize
		}
		copy(cbuf.buf.Data[:n], data[off:off+n])
		if err := c.client.ExecOps([]xdsclient.IOOp{{
			Kind:         xdsclient.OpWrite,
			BlobHandle:   c.stagingBlob,
			BlobOffset:   c.stagingOff,
			BufferRef:    cbuf.buf.Ref,
			BufferOffset: 0,
			Size:         n,
		}}, c.ioTimeout); err != nil {
			if c.client.HasUncompletedDMA() {
				cbuf.quarantine()
			}
			return err
		}
		if err := c.client.ExecOps([]xdsclient.IOOp{{
			Kind:         xdsclient.OpRead,
			BlobHandle:   c.stagingBlob,
			BlobOffset:   c.stagingOff,
			BufferRef:    dst.Ref,
			BufferOffset: dstOff + off,
			Size:         n,
		}}, c.ioTimeout); err != nil {
			return err
		}
		off += n
	}
	return nil
}

// writeDeviceSubSectorRMW updates a sub-ioUnit byte span inside a single ioUnit-aligned sector
// of device VRAM without altering adjacent bytes, using purely xDS P2P DMA (no vendor API).
func (c *xdsCache) writeDeviceSubSectorRMW(ctx context.Context, dst *DeviceBuffer, dstOff uint64, data []byte) error {
	if len(data) == 0 {
		return nil
	}
	sectorBase := alignDownU64(dstOff, c.ioUnit)
	inSector := dstOff - sectorBase
	if inSector+uint64(len(data)) > c.ioUnit || sectorBase+c.ioUnit > dst.Size {
		return syscall.EINVAL
	}

	c.stagingMu.Lock()
	defer c.stagingMu.Unlock()

	cbuf, err := c.acquireCPUBuf(ctx)
	if err != nil {
		return err
	}
	defer cbuf.release()

	// 1. Save existing sector from device VRAM -> staging slot -> CPU hugepage buffer.
	if err := c.client.ExecOps([]xdsclient.IOOp{{
		Kind:         xdsclient.OpWrite,
		BlobHandle:   c.stagingBlob,
		BlobOffset:   c.stagingOff,
		BufferRef:    dst.Ref,
		BufferOffset: sectorBase,
		Size:         c.ioUnit,
	}}, c.ioTimeout); err != nil {
		return err
	}
	if err := c.client.ExecOps([]xdsclient.IOOp{{
		Kind:         xdsclient.OpRead,
		BlobHandle:   c.stagingBlob,
		BlobOffset:   c.stagingOff,
		BufferRef:    cbuf.buf.Ref,
		BufferOffset: 0,
		Size:         c.ioUnit,
	}}, c.ioTimeout); err != nil {
		if c.client.HasUncompletedDMA() {
			cbuf.quarantine()
		}
		return err
	}

	// 2. Patch only the target byte span, then DMA the full sector back to device VRAM.
	copy(cbuf.buf.Data[inSector:inSector+uint64(len(data))], data)
	if err := c.client.ExecOps([]xdsclient.IOOp{{
		Kind:         xdsclient.OpWrite,
		BlobHandle:   c.stagingBlob,
		BlobOffset:   c.stagingOff,
		BufferRef:    cbuf.buf.Ref,
		BufferOffset: 0,
		Size:         c.ioUnit,
	}}, c.ioTimeout); err != nil {
		if c.client.HasUncompletedDMA() {
			cbuf.quarantine()
		}
		return err
	}
	return c.client.ExecOps([]xdsclient.IOOp{{
		Kind:         xdsclient.OpRead,
		BlobHandle:   c.stagingBlob,
		BlobOffset:   c.stagingOff,
		BufferRef:    dst.Ref,
		BufferOffset: sectorBase,
		Size:         c.ioUnit,
	}}, c.ioTimeout)
}

// --- CacheManager implementation ---

func (c *xdsCache) cache(key string, p *Page, force, dropCache bool) {
	if c.closed.Load() || p == nil || len(p.Data) == 0 {
		return
	}
	if e := c.pin(key); e != nil {
		c.unpin(e)
		return
	}
	e, err := c.populateAndPin(context.Background(), key, len(p.Data), func(_ context.Context, cbuf *xdsCPUBuf) error {
		copy(cbuf.buf.Data[:len(p.Data)], p.Data)
		return nil
	})
	if err != nil {
		if !errors.Is(err, errXDSCacheFull) && !errors.Is(err, xdsclient.ErrClosed) {
			logger.Warnf("xds cache write %s (%d bytes): %v", key, len(p.Data), err)
		} else if errors.Is(err, errXDSCacheFull) && c.metrics != nil {
			c.metrics.cacheDrops.Add(1)
		}
		return
	}
	c.unpin(e)
}

func (c *xdsCache) remove(key string, staging bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed.Load() {
		return
	}
	e := c.entries[key]
	if e == nil {
		return
	}
	delete(c.entries, key)
	c.lruRemoveLocked(e)
	c.used -= int64(e.size)
	e.evicted = true
	if e.pins == 0 {
		c.freeSlots = append(c.freeSlots, e.slot)
		c.cond.Signal()
	}
}

func (c *xdsCache) load(key string) (ReadCloser, error) {
	e := c.pin(key)
	if e == nil {
		return nil, errNotCached
	}
	return &xdsBlockReader{cache: c, entry: e}, nil
}

func (c *xdsCache) exist(key string) (string, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed.Load() {
		return "", false
	}
	e := c.entries[key]
	if e == nil {
		return "", false
	}
	c.lruTouchLocked(e)
	return "xds:" + c.serviceName, true
}

func (c *xdsCache) uploaded(key string, size int) {}
func (c *xdsCache) stage(key string, data []byte, tierID uint8) (string, error) {
	return "", errXDSNotSupported
}
func (c *xdsCache) removeStage(key string) error     { return nil }
func (c *xdsCache) isEmpty() bool                    { return c.closed.Load() }
func (c *xdsCache) getMetrics() *cacheManagerMetrics { return c.metrics }

func (c *xdsCache) stats() (int64, int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return int64(len(c.entries)), c.used
}

func (c *xdsCache) usedMemory() int64 {
	c.cpuMu.Lock()
	n := len(c.cpuAll)
	c.cpuMu.Unlock()
	return int64(n) * int64(c.slotSize)
}

// xdsBlockReader provides CPU ReadAt access to a pinned xDS cached block (used by POSIX/FUSE reads).
type xdsBlockReader struct {
	cache       *xdsCache
	entry       *xdsEntry
	closed      atomic.Bool
	quarantined atomic.Bool
}

func (r *xdsBlockReader) ReadAt(p []byte, off int64) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	if off < 0 || off >= int64(r.entry.size) {
		return 0, io.EOF
	}
	want := int64(len(p))
	if off+want > int64(r.entry.size) {
		want = int64(r.entry.size) - off
	}
	ioUnit := r.cache.ioUnit
	alignedStart := alignDownU64(uint64(off), ioUnit)
	alignedEnd := alignUpU64(uint64(off+want), ioUnit)
	alignedLen := alignedEnd - alignedStart

	cbuf, err := r.cache.acquireCPUBuf(context.Background())
	if err != nil {
		return 0, err
	}
	defer cbuf.release()

	if err := r.cache.client.ExecOps([]xdsclient.IOOp{{
		Kind:         xdsclient.OpRead,
		BlobHandle:   r.entry.blobHandle,
		BlobOffset:   r.entry.blobOff + alignedStart,
		BufferRef:    cbuf.buf.Ref,
		BufferOffset: 0,
		Size:         alignedLen,
	}}, r.cache.ioTimeout); err != nil {
		if r.cache.client.HasUncompletedDMA() {
			cbuf.quarantine()
			r.quarantined.Store(true)
		}
		return 0, err
	}

	delta := uint64(off) - alignedStart
	copy(p[:want], cbuf.buf.Data[delta:delta+uint64(want)])
	if want < int64(len(p)) {
		return int(want), io.EOF
	}
	return int(want), nil
}

func (r *xdsBlockReader) Close() error {
	if r.closed.CompareAndSwap(false, true) && !r.quarantined.Load() {
		r.cache.unpin(r.entry)
	}
	return nil
}

var _ CacheManager = (*xdsCache)(nil)
