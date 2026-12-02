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
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/juicedata/juicefs/pkg/xdsclient"
)

var errXDSCacheFull = errors.New("xds cache is full")

const (
	defaultXDSIOUTimeout = 30 * time.Second
	defaultXDSCPUPoolCap = 16
	maxXDSCPUPoolCap     = 64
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

// xdsBlockKey uniquely identifies an immutable JuiceFS block without heap-allocated strings.
type xdsBlockKey struct {
	sliceID uint64
	indx    uint32
}

type xdsStagingSlot struct {
	blob uintptr
	off  uint64
}

// xdsEntry tracks one JuiceFS block stored in an aligned xDS blob slot.
// Intrusive doubly-linked pointers maintain O(1) LRU order with zero per-entry heap wrapper.
type xdsEntry struct {
	key        xdsBlockKey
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

// xdsCache implements an independent bypass NVMe-to-VRAM block cache on top of xds_service.
// Regular CPU/POSIX I/O stays on JuiceFS's native CacheManager; xdsCache serves device-memory
// reads (and explicit warmup/invalidation) without polluting or blocking the CPU path.
//
// Strict global resource acquisition order (deadlock-free DAG):
//
//  1. cachedStore.currentDownload (outermost, storage download paths only)
//  2. xdsCache slot / entry pin   (acquireSlot / pin / pinBatch)
//  3. xdsCache.stagingPool        (unaligned staging/RMW paths only)
//  4. xdsCache CPU buffer         (acquireCPUBuf — leaf resource, never waits for 1..3)
type xdsCache struct {
	client      xdsTransport
	serviceName string
	ioUnit      uint64
	blobSize    uint64
	slotSize    uint64
	slotsPerBlb uint32
	maxBlobs    int
	eviction    string
	ioTimeout   time.Duration

	// Reserved slots allocated at startup for hardware-agnostic zero-fill and unaligned staging/RMW.
	zeroBlob      uintptr
	zeroOff       uint64
	stagingPool   chan xdsStagingSlot
	stagingCap    int
	reservedSlots int

	// Reusable pool of xDS shared hugepage CPU buffers (zero-copy DMA with xds_service).
	cpuPool       chan *xdsCPUBuf
	decompSem     chan struct{} // bounds concurrent CPU decompression to GOMAXPROCS while allowing up to 64 network downloads
	cpuMu         sync.Mutex
	cpuAll        []*xdsCPUBuf
	cpuPoolCap    int // immutable initial max capacity
	cpuAllocLimit int // guarded by cpuMu; shrinks gracefully if hugepage alloc hits ENOMEM
	closeMu       sync.RWMutex
	closeCh       chan struct{}
	cpuWG         sync.WaitGroup

	mu         sync.Mutex
	cond       *sync.Cond
	closed     atomic.Bool
	growing    bool
	waveBudget int
	blobs      []uintptr
	freeSlots  []uint32
	entries    map[xdsBlockKey]*xdsEntry
	loading    map[xdsBlockKey]*xdsLoadCall
	lruHead    *xdsEntry
	lruTail    *xdsEntry
	used       int64
}

func alignUpU64(v, align uint64) uint64 {
	return (v + align - 1) &^ (align - 1)
}

func alignDownU64(v, align uint64) uint64 {
	return v &^ (align - 1)
}

func newXDSCache(config *Config) (*xdsCache, error) {
	cli, err := xdsclient.Connect(xdsclient.Config{
		ServiceName: config.XDSService,
		Rank:        config.XDSRank,
		WorldSize:   config.XDSWorldSize,
		QueueDepth:  config.XDSQueueDepth,
	})
	if err != nil {
		return nil, err
	}
	xc, err := newXDSCacheWithTransport(cli, config)
	if err != nil {
		_ = cli.Close()
		return nil, err
	}
	return xc, nil
}

func newXDSCacheWithTransport(client xdsTransport, config *Config) (*xdsCache, error) {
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
	if config.XDSCacheSize > 0 {
		wantBlobs := int((config.XDSCacheSize + meta.BlobSizeBytes - 1) / meta.BlobSizeBytes)
		if wantBlobs < 1 {
			wantBlobs = 1
		}
		if wantBlobs < maxBlobs {
			maxBlobs = wantBlobs
		}
	}
	totalSlots := uint64(maxBlobs) * uint64(slotsPerBlob)
	if totalSlots < 3 {
		return nil, fmt.Errorf("xds: need at least 3 slots (have %d blobs * %d slots/blob)", maxBlobs, slotsPerBlob)
	}
	stagingCap := 1
	if totalSlots >= 32 {
		stagingCap = min(8, int(totalSlots/16))
	}
	reservedSlots := 1 + stagingCap
	dataSlots := int(totalSlots) - reservedSlots
	waveBudget := 0
	if dataSlots >= 4 {
		waveBudget = dataSlots / 2
	}

	timeout := config.GetTimeout
	if timeout <= 0 {
		timeout = defaultXDSIOUTimeout
	}
	poolCap := defaultXDSCPUPoolCap
	if config.MaxDownload > 0 {
		poolCap = min(config.MaxDownload, maxXDSCPUPoolCap)
	}
	if poolCap < 2 {
		poolCap = 2
	}

	c := &xdsCache{
		client:        client,
		serviceName:   config.XDSService,
		ioUnit:        meta.IOUnitSize,
		blobSize:      meta.BlobSizeBytes,
		slotSize:      slotSize,
		slotsPerBlb:   slotsPerBlob,
		maxBlobs:      maxBlobs,
		eviction:      config.CacheEviction,
		ioTimeout:     timeout,
		stagingPool:   make(chan xdsStagingSlot, stagingCap),
		stagingCap:    stagingCap,
		reservedSlots: reservedSlots,
		waveBudget:    waveBudget,
		cpuPool:       make(chan *xdsCPUBuf, poolCap),
		decompSem:     make(chan struct{}, max(2, runtime.GOMAXPROCS(0))),
		cpuPoolCap:    poolCap,
		cpuAllocLimit: poolCap,
		closeCh:       make(chan struct{}),
		entries:       make(map[xdsBlockKey]*xdsEntry, 1024),
		loading:       make(map[xdsBlockKey]*xdsLoadCall),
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
	for len(c.freeSlots) < c.reservedSlots || len(c.blobs) < initBlobs {
		if len(c.blobs) >= c.maxBlobs {
			break
		}
		if err := leaseBlob(); err != nil {
			if len(c.freeSlots) >= c.reservedSlots {
				break
			}
			return err
		}
	}
	if len(c.freeSlots) < c.reservedSlots {
		return fmt.Errorf("xds: unable to reserve %d zero/staging slots", c.reservedSlots)
	}

	zeroSlot := c.freeSlots[0]
	c.zeroBlob, c.zeroOff = c.slotLocationLocked(zeroSlot)
	for i := 0; i < c.stagingCap; i++ {
		bh, bo := c.slotLocationLocked(c.freeSlots[1+i])
		c.stagingPool <- xdsStagingSlot{blob: bh, off: bo}
	}
	c.freeSlots = c.freeSlots[c.reservedSlots:]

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
	if !c.closed.Load() && len(c.cpuAll) < c.cpuAllocLimit {
		raw, err := c.client.AllocCPUBuffer(c.slotSize)
		if err != nil {
			// If hugepages are exhausted while existing buffers are still circulating in a healthy
			// session, gracefully cap the pool size and wait for a returned buffer instead of failing.
			if len(c.cpuAll) > 0 && !c.closed.Load() && c.client.Faulted() == nil && !c.client.HasUncompletedDMA() {
				c.cpuAllocLimit = len(c.cpuAll)
				c.cpuMu.Unlock()
			} else {
				c.cpuMu.Unlock()
				c.cpuWG.Done()
				return nil, err
			}
		} else {
			b := &xdsCPUBuf{buf: raw, cache: c}
			b.refs.Store(1)
			c.cpuAll = append(c.cpuAll, b)
			c.cpuMu.Unlock()
			return b, nil
		}
	} else {
		c.cpuMu.Unlock()
	}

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

// tryAcquireCPUBuf opportunistically borrows an extra CPU buffer without blocking (used to
// expand multi-slot staging waves without risking hold-and-wait deadlock across concurrent callers).
func (c *xdsCache) tryAcquireCPUBuf() (*xdsCPUBuf, bool) {
	if c.client.Faulted() != nil {
		return nil, false
	}
	c.closeMu.RLock()
	if c.closed.Load() {
		c.closeMu.RUnlock()
		return nil, false
	}
	c.cpuWG.Add(1)
	c.closeMu.RUnlock()

	select {
	case b := <-c.cpuPool:
		b.refs.Store(1)
		return b, true
	default:
	}

	c.cpuMu.Lock()
	if !c.closed.Load() && len(c.cpuAll) < c.cpuAllocLimit {
		raw, err := c.client.AllocCPUBuffer(c.slotSize)
		if err != nil {
			if len(c.cpuAll) > 0 && !c.closed.Load() && c.client.Faulted() == nil && !c.client.HasUncompletedDMA() {
				c.cpuAllocLimit = len(c.cpuAll)
			}
			c.cpuMu.Unlock()
			c.cpuWG.Done()
			return nil, false
		}
		b := &xdsCPUBuf{buf: raw, cache: c}
		b.refs.Store(1)
		c.cpuAll = append(c.cpuAll, b)
		c.cpuMu.Unlock()
		return b, true
	}
	c.cpuMu.Unlock()
	c.cpuWG.Done()
	return nil, false
}

func (c *xdsCache) acquireStagingSlot(ctx context.Context) (xdsStagingSlot, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return xdsStagingSlot{}, err
	}
	if err := c.client.Faulted(); err != nil {
		return xdsStagingSlot{}, err
	}
	if c.closed.Load() {
		return xdsStagingSlot{}, xdsclient.ErrClosed
	}
	select {
	case s := <-c.stagingPool:
		return s, nil
	default:
	}
	select {
	case s := <-c.stagingPool:
		return s, nil
	case <-c.client.FaultCh():
		if err := c.client.Faulted(); err != nil {
			return xdsStagingSlot{}, err
		}
		return xdsStagingSlot{}, xdsclient.ErrTimeout
	case <-c.closeCh:
		return xdsStagingSlot{}, xdsclient.ErrClosed
	case <-ctx.Done():
		return xdsStagingSlot{}, ctx.Err()
	}
}

func (c *xdsCache) tryAcquireStagingSlot() (xdsStagingSlot, bool) {
	if c.closed.Load() || c.client.Faulted() != nil {
		return xdsStagingSlot{}, false
	}
	select {
	case s := <-c.stagingPool:
		return s, true
	default:
		return xdsStagingSlot{}, false
	}
}

func (c *xdsCache) releaseStagingSlot(s xdsStagingSlot) {
	if s.blob == 0 || c.closed.Load() {
		return
	}
	select {
	case c.stagingPool <- s:
	default:
	}
}

// tryAcquireWaveBudget non-blockingly reserves up to want multi-block wave pin tokens from the
// global <= totalDataSlots/2 budget. Returning 0 instructs the caller to fall back to single-slot
// streaming (W=1), guaranteeing multi-caller deadlock freedom for any cache size.
func (c *xdsCache) tryAcquireWaveBudget(want int) int {
	if want < 2 {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.waveBudget < 2 {
		return 0
	}
	grant := min(want, c.waveBudget)
	c.waveBudget -= grant
	return grant
}

func (c *xdsCache) releaseWaveBudget(n int) {
	if n <= 0 {
		return
	}
	c.mu.Lock()
	c.waveBudget += n
	c.mu.Unlock()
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
func (c *xdsCache) pin(key xdsBlockKey) *xdsEntry {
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

var (
	xdsPinnedPool = sync.Pool{
		New: func() any {
			s := make([]*xdsEntry, 0, 256)
			return &s
		},
	}
	xdsIOOpPool = sync.Pool{
		New: func() any {
			s := make([]xdsclient.IOOp, 0, 256)
			return &s
		},
	}
)

func borrowXDSPinned(hint int) *[]*xdsEntry {
	p := xdsPinnedPool.Get().(*[]*xdsEntry)
	if cap(*p) < hint {
		*p = make([]*xdsEntry, 0, hint)
	} else {
		*p = (*p)[:0]
	}
	return p
}

func releaseXDSPinned(p *[]*xdsEntry) {
	if p == nil {
		return
	}
	s := *p
	clear(s)
	if cap(s) > 16384 {
		return
	}
	*p = s[:0]
	xdsPinnedPool.Put(p)
}

func borrowXDSIOOps(hint int) *[]xdsclient.IOOp {
	p := xdsIOOpPool.Get().(*[]xdsclient.IOOp)
	if cap(*p) < hint {
		*p = make([]xdsclient.IOOp, 0, hint)
	} else {
		*p = (*p)[:0]
	}
	return p
}

func releaseXDSIOOps(p *[]xdsclient.IOOp) {
	if p == nil {
		return
	}
	s := *p
	clear(s)
	if cap(s) > 16384 {
		return
	}
	*p = s[:0]
	xdsIOOpPool.Put(p)
}

// coalesceSortedReadOps orders hitOps by (BlobHandle, BlobOffset) using O(N log N) pdqsort
// and merges newly adjacent same-slot ranges into OpRead/OpReadV (recovering OpReadV throughput
// for unsorted dense KV-cache batches and interleaved sparse zero-fills).
func coalesceSortedReadOps(ops []xdsclient.IOOp, slotSize uint64) []xdsclient.IOOp {
	slices.SortFunc(ops, func(a, b xdsclient.IOOp) int {
		if a.BlobHandle != b.BlobHandle {
			return cmp.Compare(a.BlobHandle, b.BlobHandle)
		}
		if a.BlobOffset != b.BlobOffset {
			return cmp.Compare(a.BlobOffset, b.BlobOffset)
		}
		if a.BufferRef != b.BufferRef {
			return cmp.Compare(a.BufferRef, b.BufferRef)
		}
		return cmp.Compare(a.BufferOffset, b.BufferOffset)
	})
	canMerge := false
	for i := 1; i < len(ops); i++ {
		prev, cur := &ops[i-1], &ops[i]
		if prev.BlobHandle == cur.BlobHandle &&
			prev.BlobOffset/slotSize == cur.BlobOffset/slotSize &&
			prev.BlobOffset+prev.Size == cur.BlobOffset {
			canMerge = true
			break
		}
	}
	if !canMerge {
		return ops
	}
	out := ops[:0]
	for i := range ops {
		op := ops[i]
		if op.Kind == xdsclient.OpRead {
			out = appendCoalescedReadOp(out, slotSize, op.BlobHandle, op.BlobOffset, op.Size, op.BufferRef, op.BufferOffset)
			continue
		}
		if op.Kind == xdsclient.OpReadV && len(op.Slices) > 0 {
			if n := len(out); n > 0 {
				last := &out[n-1]
				if last.BlobHandle == op.BlobHandle &&
					last.BlobOffset/slotSize == op.BlobOffset/slotSize &&
					last.BlobOffset+last.Size == op.BlobOffset {
					off := op.BlobOffset
					for _, sl := range op.Slices {
						out = appendCoalescedReadOp(out, slotSize, op.BlobHandle, off, sl.Length, sl.BufferRef, sl.Offset)
						off += sl.Length
					}
					continue
				}
			}
		}
		out = append(out, op)
	}
	clear(ops[len(out):])
	return out
}

// pinBatch looks up and pins all aligned tasks under a single mutex acquisition, building
// coalesced hitOps directly and returning any uncached tasks as misses.
// Sparse zero-fills stripe across the entire zeroSlot to avoid single-LBA SSD contention
// and coalesce into OpReadV. Unsorted multi-hit batches are stably sorted & coalesced
// outside c.mu.
func (c *xdsCache) pinBatch(tasks []alignedBlockTask) (pinnedPtr *[]*xdsEntry, hitOpsPtr *[]xdsclient.IOOp, misses []alignedBlockTask, hitCnt int, hitBytes int64) {
	pinnedPtr = borrowXDSPinned(len(tasks))
	hitOpsPtr = borrowXDSIOOps(len(tasks))
	pinned := *pinnedPtr
	hitOps := *hitOpsPtr

	var (
		zeroCursor uint64
		zeroCnt    int
		zeroBytes  uint64
		uniqSlots  [16]*xdsEntry
		nSlots     int
		manySlots  bool
	)

	c.mu.Lock()
	if c.closed.Load() {
		c.mu.Unlock()
		releaseXDSPinned(pinnedPtr)
		releaseXDSIOOps(hitOpsPtr)
		misses = append(misses, tasks...)
		return nil, nil, misses, 0, 0
	}
	for i := range tasks {
		t := &tasks[i]
		if t.sliceID == 0 {
			if zeroCursor+t.length > c.slotSize {
				zeroCursor = 0
			}
			hitOps = appendCoalescedReadOp(hitOps, c.slotSize, c.zeroBlob, c.zeroOff+zeroCursor, t.length, t.dstRef, t.dstOff)
			zeroCursor += t.length
			zeroCnt++
			zeroBytes += t.length
			continue
		}
		if e := c.entries[t.key]; e != nil {
			e.pins++
			c.lruTouchLocked(e)
			pinned = append(pinned, e)
			hitOps = appendCoalescedReadOp(hitOps, c.slotSize, e.blobHandle, e.blobOff+t.blockOff, t.length, t.dstRef, t.dstOff)
			hitCnt++
			hitBytes += int64(t.length)
			if !manySlots {
				seen := false
				for j := 0; j < nSlots; j++ {
					if uniqSlots[j] == e {
						seen = true
						break
					}
				}
				if !seen {
					if nSlots < len(uniqSlots) {
						uniqSlots[nSlots] = e
						nSlots++
					} else {
						manySlots = true
					}
				}
			}
			continue
		}
		misses = append(misses, *t)
	}
	c.mu.Unlock()

	// Only sort & coalesce unsorted hitOps when slot fill density is >=25% (e.g. dense KV-cache
	// pages within a few 4 MiB blocks or interleaved sparse reads). Sparse random 4K batches
	// across many blocks rarely coalesce and sorting them wastes CPU & hurts SSD channel striping.
	totalHits := hitCnt + zeroCnt
	if len(hitOps) >= 8 && len(hitOps) > totalHits/2 && !manySlots {
		effSlots := nSlots
		if zeroCnt > 0 {
			effSlots++
		}
		totalHitBytes := uint64(hitBytes) + zeroBytes
		if effSlots > 0 && totalHitBytes*4 >= uint64(effSlots)*c.slotSize {
			hitOps = coalesceSortedReadOps(hitOps, c.slotSize)
		}
	}
	*pinnedPtr = pinned
	*hitOpsPtr = hitOps
	return pinnedPtr, hitOpsPtr, misses, hitCnt, hitBytes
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
		return e.slot, e.blobHandle, e.blobOff, true
	}
	return 0, 0, 0, false
}

// populateAndPin loads a missing block directly into a pooled xDS hugepage CPU buffer via fillFn,
// writes it into an xDS NVMe slot, publishes it to the cache, and returns the entry already pinned.
// Acquires Slot BEFORE CPUBuf (global rank 2 -> 4) so misses can never deadlock with CPU hit reads.
func (c *xdsCache) populateAndPin(ctx context.Context, key xdsBlockKey, blockSize int, fillFn func(ctx context.Context, cbuf *xdsCPUBuf) error) (*xdsEntry, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if uint64(blockSize) > c.slotSize {
		return nil, fmt.Errorf("xds: block %d_%d size %d exceeds slot size %d", key.sliceID, key.indx, blockSize, c.slotSize)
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
	st, err := c.acquireStagingSlot(ctx)
	if err != nil {
		return err
	}
	quarantineStage := false
	defer func() {
		if !quarantineStage {
			c.releaseStagingSlot(st)
		}
	}()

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
			BlobHandle:   st.blob,
			BlobOffset:   st.off,
			BufferRef:    cbuf.buf.Ref,
			BufferOffset: 0,
			Size:         n,
		}}, c.ioTimeout); err != nil {
			if c.client.HasUncompletedDMA() {
				cbuf.quarantine()
				quarantineStage = true
			}
			return err
		}
		if err := c.client.ExecOps([]xdsclient.IOOp{{
			Kind:         xdsclient.OpRead,
			BlobHandle:   st.blob,
			BlobOffset:   st.off,
			BufferRef:    dst.Ref,
			BufferOffset: dstOff + off,
			Size:         n,
		}}, c.ioTimeout); err != nil {
			if c.client.HasUncompletedDMA() {
				quarantineStage = true
			}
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

	st, err := c.acquireStagingSlot(ctx)
	if err != nil {
		return err
	}
	quarantineStage := false
	defer func() {
		if !quarantineStage {
			c.releaseStagingSlot(st)
		}
	}()

	cbuf, err := c.acquireCPUBuf(ctx)
	if err != nil {
		return err
	}
	defer cbuf.release()

	// 1. Save existing sector from device VRAM -> staging slot -> CPU hugepage buffer.
	if err := c.client.ExecOps([]xdsclient.IOOp{{
		Kind:         xdsclient.OpWrite,
		BlobHandle:   st.blob,
		BlobOffset:   st.off,
		BufferRef:    dst.Ref,
		BufferOffset: sectorBase,
		Size:         c.ioUnit,
	}}, c.ioTimeout); err != nil {
		if c.client.HasUncompletedDMA() {
			quarantineStage = true
		}
		return err
	}
	if err := c.client.ExecOps([]xdsclient.IOOp{{
		Kind:         xdsclient.OpRead,
		BlobHandle:   st.blob,
		BlobOffset:   st.off,
		BufferRef:    cbuf.buf.Ref,
		BufferOffset: 0,
		Size:         c.ioUnit,
	}}, c.ioTimeout); err != nil {
		if c.client.HasUncompletedDMA() {
			cbuf.quarantine()
			quarantineStage = true
		}
		return err
	}

	// 2. Patch only the target byte span, then DMA the full sector back to device VRAM.
	copy(cbuf.buf.Data[inSector:inSector+uint64(len(data))], data)
	if err := c.client.ExecOps([]xdsclient.IOOp{{
		Kind:         xdsclient.OpWrite,
		BlobHandle:   st.blob,
		BlobOffset:   st.off,
		BufferRef:    cbuf.buf.Ref,
		BufferOffset: 0,
		Size:         c.ioUnit,
	}}, c.ioTimeout); err != nil {
		if c.client.HasUncompletedDMA() {
			cbuf.quarantine()
			quarantineStage = true
		}
		return err
	}
	if err := c.client.ExecOps([]xdsclient.IOOp{{
		Kind:         xdsclient.OpRead,
		BlobHandle:   st.blob,
		BlobOffset:   st.off,
		BufferRef:    dst.Ref,
		BufferOffset: sectorBase,
		Size:         c.ioUnit,
	}}, c.ioTimeout); err != nil {
		if c.client.HasUncompletedDMA() {
			quarantineStage = true
		}
		return err
	}
	return nil
}

// --- Bypass cache maintenance & unaligned CPU-staging read helpers ---

// readEntryCPU reads dst from an already-pinned xDS slot into host memory via a pooled CPU buffer.
// Returns quarantined=true if an xDS DMA timed out with uncompleted DMA so the caller keeps e pinned.
func (c *xdsCache) readEntryCPU(ctx context.Context, e *xdsEntry, off int, dst []byte) (quarantined bool, err error) {
	if len(dst) == 0 {
		return false, nil
	}
	if off < 0 || off+len(dst) > int(e.size) {
		return false, io.ErrUnexpectedEOF
	}
	alignedStart := alignDownU64(uint64(off), c.ioUnit)
	alignedEnd := alignUpU64(uint64(off+len(dst)), c.ioUnit)
	alignedLen := alignedEnd - alignedStart

	cbuf, err := c.acquireCPUBuf(ctx)
	if err != nil {
		return false, err
	}
	defer cbuf.release()

	if err := c.client.ExecOps([]xdsclient.IOOp{{
		Kind:         xdsclient.OpRead,
		BlobHandle:   e.blobHandle,
		BlobOffset:   e.blobOff + alignedStart,
		BufferRef:    cbuf.buf.Ref,
		BufferOffset: 0,
		Size:         alignedLen,
	}}, c.ioTimeout); err != nil {
		if c.client.HasUncompletedDMA() {
			cbuf.quarantine()
			return true, err
		}
		return false, err
	}

	delta := uint64(off) - alignedStart
	copy(dst, cbuf.buf.Data[delta:delta+uint64(len(dst))])
	return false, nil
}

func (c *xdsCache) remove(key xdsBlockKey) {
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

func (c *xdsCache) exist(key xdsBlockKey) (string, bool) {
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

func (c *xdsCache) stats() (int64, int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return int64(len(c.entries)), c.used
}
