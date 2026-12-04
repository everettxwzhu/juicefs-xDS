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
	"bytes"
	"context"
	"errors"
	"io"
	"math/rand"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"github.com/juicedata/juicefs/pkg/object"
	"github.com/juicedata/juicefs/pkg/xdsclient"
)

// fakeXDSTransport simulates xds_service invariants in memory (alignment, blob leases,
// buffer ownership bounds, OpRead/OpWrite/OpReadV/OpWriteV) for fast deterministic tests.
type fakeXDSTransport struct {
	mu           sync.Mutex
	meta         xdsclient.Metadata
	direct       bool
	nextHandle   uintptr
	nextBufRef   uint64
	nextDevAddr  uintptr
	fakeMem      map[uintptr][]byte
	blobs        map[uintptr][]byte
	buffers      map[uint64][]byte
	execCalls    atomic.Int64
	readvCalls   atomic.Int64
	freeCPUCalls atomic.Int64
	ioDelay      time.Duration
	faultErr     error
	faultCh      chan struct{}
	faultOnce    sync.Once
	leakedDMA    atomic.Bool
	failNextExec bool
	allocErr     error
	allocBlockCh chan struct{}
	allocStarted chan struct{}
	closeCalled  atomic.Bool
	recordedOps  []xdsclient.IOOp
	onAfterExec  func(ops []xdsclient.IOOp)
}

func newFakeXDSTransport(blobSize, ioUnit uint64, blobCount int) *fakeXDSTransport {
	return &fakeXDSTransport{
		meta: xdsclient.Metadata{
			Capabilities:  xdsclient.CapGPUDirect | xdsclient.CapCPUBufferAlloc | xdsclient.CapWorkerPoll,
			BlobSizeBytes: blobSize,
			IOUnitSize:    ioUnit,
			CapacityBytes: blobSize * uint64(blobCount),
		},
		direct:      true,
		nextHandle:  0x1000,
		nextBufRef:  1,
		nextDevAddr: 0x7f0000000000,
		fakeMem:     make(map[uintptr][]byte),
		blobs:       make(map[uintptr][]byte),
		buffers:     make(map[uint64][]byte),
		faultCh:     make(chan struct{}),
	}
}

func (f *fakeXDSTransport) allocVRAM(size int) ([]byte, uintptr) {
	f.mu.Lock()
	defer f.mu.Unlock()
	b := make([]byte, size)
	addr := f.nextDevAddr
	f.nextDevAddr += uintptr(size) + 4096
	f.fakeMem[addr] = b
	return b, addr
}

func (f *fakeXDSTransport) Meta() xdsclient.Metadata { return f.meta }
func (f *fakeXDSTransport) DirectEnabled() bool      { return f.direct }
func (f *fakeXDSTransport) Faulted() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.faultErr
}
func (f *fakeXDSTransport) FaultCh() <-chan struct{} { return f.faultCh }
func (f *fakeXDSTransport) triggerFault(err error) {
	f.leakedDMA.Store(true)
	f.mu.Lock()
	if f.faultErr == nil {
		f.faultErr = err
	}
	f.mu.Unlock()
	f.faultOnce.Do(func() { close(f.faultCh) })
}
func (f *fakeXDSTransport) HasUncompletedDMA() bool { return f.leakedDMA.Load() }
func (f *fakeXDSTransport) AbortControl()           {}
func (f *fakeXDSTransport) Close() error {
	f.closeCalled.Store(true)
	return nil
}

func (f *fakeXDSTransport) RegisterDeviceBuffer(devPtr uintptr, size uint64) (uint64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	var slice []byte
	if b, ok := f.fakeMem[devPtr]; ok && uint64(len(b)) >= size {
		slice = b[:size]
	} else {
		for base, b := range f.fakeMem {
			if devPtr >= base {
				off := uint64(devPtr - base)
				if off <= uint64(len(b)) && size <= uint64(len(b))-off {
					slice = b[off : off+size]
					break
				}
			}
		}
	}
	if slice == nil {
		return 0, syscall.EINVAL
	}
	ref := f.nextBufRef
	f.nextBufRef++
	f.buffers[ref] = slice
	return ref, nil
}

func (f *fakeXDSTransport) UnregisterDeviceBuffer(bufRef uint64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if _, ok := f.buffers[bufRef]; !ok {
		return syscall.ENOENT
	}
	delete(f.buffers, bufRef)
	return nil
}

func (f *fakeXDSTransport) AllocCPUBuffer(size uint64) (*xdsclient.CPUBuffer, error) {
	f.mu.Lock()
	blockCh := f.allocBlockCh
	startedCh := f.allocStarted
	f.mu.Unlock()
	if blockCh != nil {
		if startedCh != nil {
			select {
			case startedCh <- struct{}{}:
			default:
			}
		}
		<-blockCh
		return nil, xdsclient.ErrTimeout
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.allocErr != nil {
		return nil, f.allocErr
	}
	ref := f.nextBufRef
	f.nextBufRef++
	data := make([]byte, size)
	f.buffers[ref] = data
	return &xdsclient.CPUBuffer{
		Ref:  ref,
		Addr: unsafe.Pointer(&data[0]),
		Data: data,
	}, nil
}

func (f *fakeXDSTransport) FreeCPUBuffer(buf *xdsclient.CPUBuffer) error {
	if buf == nil {
		return nil
	}
	f.freeCPUCalls.Add(1)
	return f.UnregisterDeviceBuffer(buf.Ref)
}

func (f *fakeXDSTransport) GetBlob(timeout time.Duration) (uintptr, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	maxBlobs := int(f.meta.CapacityBytes / f.meta.BlobSizeBytes)
	if len(f.blobs) >= maxBlobs {
		return 0, syscall.ETIMEDOUT
	}
	h := f.nextHandle
	f.nextHandle += 0x100
	f.blobs[h] = make([]byte, f.meta.BlobSizeBytes)
	return h, nil
}

func (f *fakeXDSTransport) ReleaseBlob(handle uintptr) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	delete(f.blobs, handle)
	return nil
}

func (f *fakeXDSTransport) ExecOps(ops []xdsclient.IOOp, timeout time.Duration) error {
	f.execCalls.Add(1)
	if f.ioDelay > 0 {
		time.Sleep(f.ioDelay)
	}
	f.mu.Lock()
	if f.failNextExec {
		f.failNextExec = false
		f.leakedDMA.Store(true)
		f.faultErr = xdsclient.ErrTimeout
		f.faultOnce.Do(func() { close(f.faultCh) })
		f.mu.Unlock()
		return xdsclient.ErrTimeout
	}
	if f.faultErr != nil {
		err := f.faultErr
		f.mu.Unlock()
		return err
	}
	hook := f.onAfterExec
	for _, op := range ops {
		cp := op
		if len(op.Slices) > 0 {
			cp.Slices = append([]xdsclient.BufferSlice(nil), op.Slices...)
		}
		f.recordedOps = append(f.recordedOps, cp)
	}
	u := f.meta.IOUnitSize
	for _, op := range ops {
		blob, ok := f.blobs[op.BlobHandle]
		if !ok {
			f.mu.Unlock()
			return syscall.EPERM
		}
		if op.BlobOffset%u != 0 {
			f.mu.Unlock()
			return syscall.EINVAL
		}
		switch op.Kind {
		case xdsclient.OpRead, xdsclient.OpWrite:
			if op.Size == 0 || op.Size%u != 0 || op.BufferOffset%u != 0 {
				f.mu.Unlock()
				return syscall.EINVAL
			}
			buf, ok := f.buffers[op.BufferRef]
			if !ok {
				f.mu.Unlock()
				return syscall.EPERM
			}
			if op.BlobOffset+op.Size > uint64(len(blob)) || op.BufferOffset+op.Size > uint64(len(buf)) {
				f.mu.Unlock()
				return syscall.EINVAL
			}
			if op.Kind == xdsclient.OpRead {
				copy(buf[op.BufferOffset:op.BufferOffset+op.Size], blob[op.BlobOffset:op.BlobOffset+op.Size])
			} else {
				copy(blob[op.BlobOffset:op.BlobOffset+op.Size], buf[op.BufferOffset:op.BufferOffset+op.Size])
			}
		case xdsclient.OpReadV:
			f.readvCalls.Add(1)
			srcOff := op.BlobOffset
			for _, s := range op.Slices {
				if s.Length == 0 || s.Length%u != 0 || s.Offset%u != 0 {
					f.mu.Unlock()
					return syscall.EINVAL
				}
				buf, ok := f.buffers[s.BufferRef]
				if !ok {
					f.mu.Unlock()
					return syscall.EPERM
				}
				if srcOff+s.Length > uint64(len(blob)) || s.Offset+s.Length > uint64(len(buf)) {
					f.mu.Unlock()
					return syscall.EINVAL
				}
				copy(buf[s.Offset:s.Offset+s.Length], blob[srcOff:srcOff+s.Length])
				srcOff += s.Length
			}
		default:
			f.mu.Unlock()
			return syscall.EINVAL
		}
	}
	f.mu.Unlock()
	if hook != nil {
		hook(ops)
	}
	return nil
}

func newTestXDSCachedStore(t *testing.T, compressAlgo string, blockSize int, blobSize uint64, blobCount int) (*cachedStore, *fakeXDSTransport) {
	t.Helper()
	storage, err := object.CreateStorage("mem", "", "", "", "")
	if err != nil {
		t.Fatalf("CreateStorage: %v", err)
	}
	return newTestXDSCachedStoreWithStorage(t, storage, compressAlgo, blockSize, blobSize, blobCount, 64<<20)
}

func newTestXDSCachedStoreWithStorage(t *testing.T, storage object.ObjectStorage, compressAlgo string, blockSize int, blobSize uint64, blobCount int, bcacheSize uint64) (*cachedStore, *fakeXDSTransport) {
	t.Helper()
	conf := Config{
		BlockSize:      blockSize,
		Compress:       compressAlgo,
		CacheDir:       "memory",
		CacheSize:      bcacheSize,
		XDSCacheSize:   blobSize * uint64(blobCount),
		CacheFullBlock: true,
		CacheEviction:  Eviction2Random,
		MaxUpload:      4,
		MaxDownload:    8,
		GetTimeout:     5 * time.Second,
		PutTimeout:     5 * time.Second,
		BufferSize:     32 << 20,
	}
	conf.SelfCheck("test-xds-uuid")
	s := NewCachedStore(storage, conf, nil).(*cachedStore)
	tr := newFakeXDSTransport(blobSize, 4096, blobCount)
	xc, err := newXDSCacheWithTransport(tr, &conf)
	if err != nil {
		t.Fatalf("newXDSCacheWithTransport: %v", err)
	}
	xc.serviceName = "test_xds"
	s.xds = xc
	return s, tr
}

func writeTestSlice(t *testing.T, s *cachedStore, id uint64, data []byte) {
	t.Helper()
	w := s.NewWriter(id, 0)
	n, err := w.WriteAt(data, 0)
	if err != nil || n != len(data) {
		t.Fatalf("WriteAt: n=%d err=%v", n, err)
	}
	if err := w.Finish(len(data)); err != nil {
		t.Fatalf("Finish: %v", err)
	}
}

func TestXDSDeviceReadAlignedColdAndWarm(t *testing.T) {
	for _, algo := range []string{"none", "lz4"} {
		t.Run(algo, func(t *testing.T) {
			const blockSize = 64 << 10 // 64 KiB
			store, tr := newTestXDSCachedStore(t, algo, blockSize, 256<<10, 4)
			defer store.Close()

			payload := make([]byte, 3*blockSize) // spans 3 blocks
			rand.New(rand.NewSource(42)).Read(payload)
			writeTestSlice(t, store, 100, payload)

			vram, devPtr := tr.allocVRAM(len(payload))
			devBuf, err := store.RegisterDeviceBuffer(devPtr, uint64(len(vram)))
			if err != nil {
				t.Fatalf("RegisterDeviceBuffer: %v", err)
			}
			defer store.UnregisterDeviceBuffer(devBuf)

			// Cold miss: populates xDS NVMe slots and P2P DMAs into vram.
			req := []DeviceReadReq{{
				SliceID:  100,
				SliceLen: len(payload),
				SliceOff: 0,
				Len:      len(payload),
				Dst:      devBuf,
				DstOff:   0,
			}}
			if err := store.ReadDeviceBatch(context.Background(), req); err != nil {
				t.Fatalf("cold ReadDeviceBatch: %v", err)
			}
			if !bytes.Equal(vram, payload) {
				t.Fatalf("cold read data mismatch")
			}

			// Warm hit: zero ObjectStorage fetch, single batched ExecOps call.
			clear(vram)
			beforeCalls := tr.execCalls.Load()
			if err := store.ReadDeviceBatch(context.Background(), req); err != nil {
				t.Fatalf("warm ReadDeviceBatch: %v", err)
			}
			if !bytes.Equal(vram, payload) {
				t.Fatalf("warm read data mismatch")
			}
			if got := tr.execCalls.Load() - beforeCalls; got != 1 {
				t.Fatalf("expected 1 batched ExecOps call on warm hit, got %d", got)
			}
		})
	}
}

func TestXDSDeviceReadUnalignedHolesAndSentinels(t *testing.T) {
	const blockSize = 64 << 10
	store, tr := newTestXDSCachedStore(t, "none", blockSize, 256<<10, 4)
	defer store.Close()

	// Non-4KiB-multiple slice length (70000 bytes).
	payload := make([]byte, 70000)
	rand.New(rand.NewSource(99)).Read(payload)
	writeTestSlice(t, store, 200, payload)

	const vramSize = 128 << 10
	vram, devPtr := tr.allocVRAM(vramSize)
	for i := range vram {
		vram[i] = 0xA5
	}
	devBuf, err := store.RegisterDeviceBuffer(devPtr, vramSize)
	if err != nil {
		t.Fatalf("RegisterDeviceBuffer: %v", err)
	}
	defer store.UnregisterDeviceBuffer(devBuf)

	// 1. Read full non-4KiB file at aligned dstOff=4096 -> aligned body P2P + RMW tail preserves sentinels.
	if err := store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
		SliceID: 200, SliceLen: len(payload), SliceOff: 0, Len: len(payload), Dst: devBuf, DstOff: 4096,
	}}); err != nil {
		t.Fatalf("non-4KiB tail read: %v", err)
	}
	if !bytes.Equal(vram[4096:4096+len(payload)], payload) {
		t.Fatal("tail read data mismatch")
	}
	if !bytes.Equal(vram[:4096], bytes.Repeat([]byte{0xA5}, 4096)) ||
		!bytes.Equal(vram[4096+len(payload):], bytes.Repeat([]byte{0xA5}, vramSize-4096-len(payload))) {
		t.Fatal("tail read corrupted adjacent VRAM sentinel bytes")
	}

	// 2. Unaligned dstOff=513 and unaligned sliceOff=333 spanning multiple sectors.
	for i := range vram {
		vram[i] = 0xCC
	}

	const (
		sliceOff = 333
		dstOff   = 513
		readLen  = 12345
	)
	if err := store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
		SliceID: 200, SliceLen: len(payload), SliceOff: sliceOff, Len: readLen, Dst: devBuf, DstOff: dstOff,
	}}); err != nil {
		t.Fatalf("unaligned read: %v", err)
	}
	if !bytes.Equal(vram[dstOff:dstOff+readLen], payload[sliceOff:sliceOff+readLen]) {
		t.Fatal("unaligned read data mismatch")
	}
	if !bytes.Equal(vram[:dstOff], bytes.Repeat([]byte{0xCC}, dstOff)) ||
		!bytes.Equal(vram[dstOff+readLen:], bytes.Repeat([]byte{0xCC}, vramSize-dstOff-readLen)) {
		t.Fatal("unaligned read corrupted sentinel bytes")
	}

	// 3. Sparse hole (SliceID == 0) zero-fill via zeroSlot (aligned + unaligned).
	if err := store.ReadDeviceBatch(context.Background(), []DeviceReadReq{
		{SliceID: 0, Len: 8192, Dst: devBuf, DstOff: 16384},
		{SliceID: 0, Len: 777, Dst: devBuf, DstOff: 25000},
	}); err != nil {
		t.Fatalf("sparse hole read: %v", err)
	}
	if !bytes.Equal(vram[16384:16384+8192], make([]byte, 8192)) ||
		!bytes.Equal(vram[25000:25000+777], make([]byte, 777)) ||
		vram[24999] != 0xCC || vram[25777] != 0xCC {
		t.Fatal("sparse hole zero-fill or sentinel check failed")
	}

	// 4. Out-of-bounds envelope rejected with EINVAL.
	err = store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
		SliceID: 200, SliceLen: len(payload), SliceOff: 0, Len: 100, Dst: devBuf, DstOff: vramSize - 10,
	}})
	if !errors.Is(err, syscall.EINVAL) {
		t.Fatalf("expected EINVAL for out-of-bounds dst, got %v", err)
	}
}

func TestXDSReadVCoalescingWithinSlot(t *testing.T) {
	const blockSize = 64 << 10
	store, tr := newTestXDSCachedStore(t, "none", blockSize, 256<<10, 4)
	defer store.Close()

	payload := make([]byte, blockSize)
	rand.New(rand.NewSource(7)).Read(payload)
	writeTestSlice(t, store, 300, payload)

	// Warm via FillCache (verifies CacheManager integration).
	if err := store.FillCache(300, uint32(len(payload)), nil); err != nil {
		t.Fatalf("FillCache: %v", err)
	}
	var existed bool
	_ = store.CheckCache(300, uint32(len(payload)), nil, func(ok bool, loc string, size int) {
		existed = ok
	})
	if !existed {
		t.Fatal("expected block cached after FillCache")
	}

	vram, devPtr := tr.allocVRAM(64 << 10)
	devBuf, _ := store.RegisterDeviceBuffer(devPtr, uint64(len(vram)))
	defer store.UnregisterDeviceBuffer(devBuf)

	// Adjacent source bytes [0..4K) and [4K..8K) scattered to non-contiguous VRAM offsets 32K and 8K.
	beforeReadv := tr.readvCalls.Load()
	if err := store.ReadDeviceBatch(context.Background(), []DeviceReadReq{
		{SliceID: 300, SliceLen: blockSize, SliceOff: 0, Len: 4096, Dst: devBuf, DstOff: 32768},
		{SliceID: 300, SliceLen: blockSize, SliceOff: 4096, Len: 4096, Dst: devBuf, DstOff: 8192},
	}); err != nil {
		t.Fatalf("scatter ReadDeviceBatch: %v", err)
	}
	if tr.readvCalls.Load() != beforeReadv+1 {
		t.Fatalf("expected adjacent source scatter to coalesce into 1 OpReadV")
	}
	if !bytes.Equal(vram[32768:32768+4096], payload[0:4096]) ||
		!bytes.Equal(vram[8192:8192+4096], payload[4096:8192]) {
		t.Fatal("scatter readv data mismatch")
	}

	// Verify EvictCache removes block.
	_ = store.EvictCache(300, uint32(len(payload)), nil)
	_ = store.CheckCache(300, uint32(len(payload)), nil, func(ok bool, loc string, size int) {
		existed = ok
	})
	if existed {
		t.Fatal("expected block evicted after EvictCache")
	}
}

func TestXDSPinSafetyUnderConcurrentEviction(t *testing.T) {
	// Tiny cache: 1 blob of 256 KiB = 4 slots (2 reserved + only 2 cache slots!) with 12 distinct blocks.
	const blockSize = 64 << 10
	store, tr := newTestXDSCachedStore(t, "none", blockSize, 256<<10, 1)
	defer store.Close()
	tr.ioDelay = 50 * time.Microsecond

	const numSlices = 12
	expected := make([][]byte, numSlices)
	for i := range numSlices {
		data := bytes.Repeat([]byte{byte(i + 1), byte(i ^ 0x5A)}, blockSize/2)
		expected[i] = data
		writeTestSlice(t, store, uint64(500+i), data)
	}

	const workers = 8
	var wg sync.WaitGroup
	errCh := make(chan error, workers)
	for wid := range workers {
		wg.Go(func() {
			vram, devPtr := tr.allocVRAM(blockSize)
			devBuf, err := store.RegisterDeviceBuffer(devPtr, uint64(len(vram)))
			if err != nil {
				errCh <- err
				return
			}
			defer store.UnregisterDeviceBuffer(devBuf)

			for iter := range 24 {
				idx := (wid + iter*3) % numSlices
				clear(vram)
				if err := store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
					SliceID: uint64(500 + idx), SliceLen: blockSize, SliceOff: 0, Len: blockSize, Dst: devBuf, DstOff: 0,
				}}); err != nil {
					errCh <- err
					return
				}
				if !bytes.Equal(vram, expected[idx]) {
					errCh <- errors.New("data corruption under concurrent eviction")
					return
				}
			}
		})
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent eviction worker failed: %v", err)
	}

	// Single batch spanning more unique blocks (6) than the entire cache capacity (2 slots),
	// mixing cached hits and cold misses, must complete cleanly without deadlocking.
	bigVRAM, bigPtr := tr.allocVRAM(6 * blockSize)
	bigBuf, err := store.RegisterDeviceBuffer(bigPtr, uint64(len(bigVRAM)))
	if err != nil {
		t.Fatalf("RegisterDeviceBuffer big: %v", err)
	}
	defer store.UnregisterDeviceBuffer(bigBuf)

	reqs := make([]DeviceReadReq, 6)
	for i := range 6 {
		reqs[i] = DeviceReadReq{
			SliceID: uint64(500 + i), SliceLen: blockSize, SliceOff: 0, Len: blockSize,
			Dst: bigBuf, DstOff: uint64(i * blockSize),
		}
	}
	if err := store.ReadDeviceBatch(context.Background(), reqs); err != nil {
		t.Fatalf("oversized mixed hit/miss batch failed: %v", err)
	}
	for i := range 6 {
		if !bytes.Equal(bigVRAM[i*blockSize:(i+1)*blockSize], expected[i]) {
			t.Fatalf("oversized batch block %d data mismatch", i)
		}
	}
}

type countingStorage struct {
	object.ObjectStorage
	getCalls atomic.Int64
}

func (s *countingStorage) Get(ctx context.Context, key string, off, limit int64, getters ...object.AttrGetter) (io.ReadCloser, error) {
	s.getCalls.Add(1)
	return s.ObjectStorage.Get(ctx, key, off, limit, getters...)
}

func TestXDSBypassIsolationAndWriteback(t *testing.T) {
	// 1. SelfCheck must preserve disk cache + writeback alongside xDS bypass.
	wbConf := Config{
		BlockSize:      64 << 10,
		CacheDir:       "/tmp/jfs-bypass-wb-check",
		CacheSize:      64 << 20,
		Writeback:      true,
		XDSService:     "jfs_xds",
		XDSCacheSize:   256 << 20,
		MaxUpload:      4,
		MaxDownload:    8,
		BufferSize:     64 << 20,
		CacheChecksum:  CsExtend,
		CacheEviction:  Eviction2Random,
		CacheFullBlock: true,
	}
	wbConf.SelfCheck("uuid-wb")
	if !wbConf.Writeback {
		t.Fatal("expected Writeback to remain enabled with disk CacheDir in xDS bypass mode")
	}
	if !wbConf.CacheEnabled() {
		t.Fatal("expected CacheEnabled() == true when CacheSize > 0")
	}

	// 2. Regular CPU ReadAt/WriteAt stay in native bcache, never pollute xDS,
	//    and remain unaffected even when the xDS session enters a faulted state.
	const blockSize = 64 << 10
	store, tr := newTestXDSCachedStore(t, "none", blockSize, 256<<10, 2)
	defer store.Close()

	payload := make([]byte, 2*blockSize)
	rand.New(rand.NewSource(123)).Read(payload)
	writeTestSlice(t, store, 600, payload)

	r := store.NewReader(600, len(payload))
	for pass := range 2 {
		p := NewOffPage(len(payload))
		n, err := r.ReadAt(context.Background(), p, 0)
		if err != nil || n != len(payload) || !bytes.Equal(p.Data, payload) {
			p.Release()
			t.Fatalf("pass %d CPU ReadAt failed: n=%d err=%v", pass, n, err)
		}
		p.Release()
	}

	if xBlocks, xBytes := store.xds.stats(); xBlocks != 0 || xBytes != 0 {
		t.Fatalf("CPU reads polluted xDS bypass cache: blocks=%d bytes=%d", xBlocks, xBytes)
	}
	var locs []string
	_ = store.CheckCache(600, uint32(len(payload)), nil, func(ok bool, loc string, size int) {
		if ok {
			locs = append(locs, loc)
		}
	})
	if len(locs) != 2 || locs[0] != "memory" || locs[1] != "memory" {
		t.Fatalf("expected CPU-read blocks only in bcache memory, got %v", locs)
	}

	// Fault xDS transport: CPU reads & writes must keep succeeding unaffected.
	tr.triggerFault(xdsclient.ErrTimeout)
	payload2 := bytes.Repeat([]byte{0x5C}, blockSize)
	writeTestSlice(t, store, 601, payload2)
	p := NewOffPage(blockSize)
	n, err := store.NewReader(601, blockSize).ReadAt(context.Background(), p, 0)
	if err != nil || n != blockSize || !bytes.Equal(p.Data, payload2) {
		p.Release()
		t.Fatalf("CPU ReadAt failed after xDS fault: n=%d err=%v", n, err)
	}
	p.Release()
}

func TestXDSBypassReusesLocalBCacheOnColdMiss(t *testing.T) {
	const blockSize = 64 << 10
	base, err := object.CreateStorage("mem", "", "", "", "")
	if err != nil {
		t.Fatalf("CreateStorage: %v", err)
	}
	cs := &countingStorage{ObjectStorage: base}
	store, tr := newTestXDSCachedStoreWithStorage(t, cs, "none", blockSize, 256<<10, 4, 64<<20)
	defer store.Close()

	// Slice 610: CPU reads first (populates bcache), then GPU cold read must reuse bcache with 0 storage GETs.
	dataA := make([]byte, 2*blockSize)
	rand.New(rand.NewSource(610)).Read(dataA)
	writeTestSlice(t, store, 610, dataA)

	p := NewOffPage(len(dataA))
	if n, err := store.NewReader(610, len(dataA)).ReadAt(context.Background(), p, 0); err != nil || n != len(dataA) {
		p.Release()
		t.Fatalf("CPU ReadAt 610: n=%d err=%v", n, err)
	}
	p.Release()
	if got := cs.getCalls.Load(); got != 2 {
		t.Fatalf("expected 2 storage GETs for CPU read, got %d", got)
	}
	if xBlocks, _ := store.xds.stats(); xBlocks != 0 {
		t.Fatalf("expected 0 xDS blocks before device read, got %d", xBlocks)
	}

	vram, devPtr := tr.allocVRAM(len(dataA))
	devBuf, err := store.RegisterDeviceBuffer(devPtr, uint64(len(vram)))
	if err != nil {
		t.Fatalf("RegisterDeviceBuffer: %v", err)
	}
	defer store.UnregisterDeviceBuffer(devBuf)

	if err := store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
		SliceID: 610, SliceLen: len(dataA), SliceOff: 0, Len: len(dataA), Dst: devBuf, DstOff: 0,
	}}); err != nil {
		t.Fatalf("GPU ReadDeviceBatch 610: %v", err)
	}
	if !bytes.Equal(vram, dataA) {
		t.Fatal("GPU read 610 data mismatch")
	}
	if got := cs.getCalls.Load(); got != 2 {
		t.Fatalf("expected GPU cold miss to reuse local bcache with 0 extra storage GETs, total GETs=%d", got)
	}
	if xBlocks, _ := store.xds.stats(); xBlocks != 2 {
		t.Fatalf("expected 2 blocks populated in xDS, got %d", xBlocks)
	}

	// Slice 611: GPU cold read without CPU read must stream from storage into xDS WITHOUT polluting bcache.
	dataB := make([]byte, 2*blockSize)
	rand.New(rand.NewSource(611)).Read(dataB)
	writeTestSlice(t, store, 611, dataB)
	clear(vram)
	if err := store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
		SliceID: 611, SliceLen: len(dataB), SliceOff: 0, Len: len(dataB), Dst: devBuf, DstOff: 0,
	}}); err != nil {
		t.Fatalf("GPU ReadDeviceBatch 611: %v", err)
	}
	if !bytes.Equal(vram, dataB) {
		t.Fatal("GPU read 611 data mismatch")
	}
	s611 := sliceForRead(611, len(dataB), store)
	for i := range 2 {
		if _, inBC := store.bcache.exist(s611.key(i)); inBC {
			t.Fatalf("GPU cold read polluted native bcache with block %d", i)
		}
		if loc, inXDS := store.xds.exist(xdsBlockKey{sliceID: 611, indx: uint32(i)}); !inXDS || loc != "xds:test_xds" {
			t.Fatalf("expected block %d in xds:test_xds, got ok=%v loc=%q", i, inXDS, loc)
		}
	}
}

func TestXDSBypassRemoveAndEvictBothCaches(t *testing.T) {
	const blockSize = 64 << 10
	store, tr := newTestXDSCachedStore(t, "none", blockSize, 256<<10, 4)
	defer store.Close()

	data := bytes.Repeat([]byte{0x7E}, blockSize)
	writeTestSlice(t, store, 620, data)
	writeTestSlice(t, store, 621, data)

	_, devPtr := tr.allocVRAM(blockSize)
	devBuf, err := store.RegisterDeviceBuffer(devPtr, blockSize)
	if err != nil {
		t.Fatalf("RegisterDeviceBuffer: %v", err)
	}
	defer store.UnregisterDeviceBuffer(devBuf)

	populateBoth := func(id uint64) (string, xdsBlockKey) {
		p := NewOffPage(blockSize)
		if _, err := store.NewReader(id, blockSize).ReadAt(context.Background(), p, 0); err != nil {
			p.Release()
			t.Fatalf("CPU read %d: %v", id, err)
		}
		p.Release()
		if err := store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
			SliceID: id, SliceLen: blockSize, SliceOff: 0, Len: blockSize, Dst: devBuf, DstOff: 0,
		}}); err != nil {
			t.Fatalf("GPU read %d: %v", id, err)
		}
		k := sliceForRead(id, blockSize, store).key(0)
		bk := xdsBlockKey{sliceID: id, indx: 0}
		if _, ok := store.bcache.exist(k); !ok {
			t.Fatalf("expected %s in bcache", k)
		}
		if _, ok := store.xds.exist(bk); !ok {
			t.Fatalf("expected %v in xds", bk)
		}
		return k, bk
	}

	k620, bk620 := populateBoth(620)
	_ = store.EvictCache(620, blockSize, nil)
	if _, ok := store.bcache.exist(k620); ok {
		t.Fatal("EvictCache did not remove block from bcache")
	}
	if _, ok := store.xds.exist(bk620); ok {
		t.Fatal("EvictCache did not remove block from xds")
	}

	k621, bk621 := populateBoth(621)
	if err := store.Remove(621, blockSize); err != nil {
		t.Fatalf("Remove 621: %v", err)
	}
	if _, ok := store.bcache.exist(k621); ok {
		t.Fatal("Remove did not remove block from bcache")
	}
	if _, ok := store.xds.exist(bk621); ok {
		t.Fatal("Remove did not remove block from xds")
	}
}

func TestXDSBypassZeroBCacheSizeStillEnablesXDS(t *testing.T) {
	const blockSize = 64 << 10
	base, err := object.CreateStorage("mem", "", "", "", "")
	if err != nil {
		t.Fatalf("CreateStorage: %v", err)
	}
	cs := &countingStorage{ObjectStorage: base}
	store, tr := newTestXDSCachedStoreWithStorage(t, cs, "none", blockSize, 256<<10, 2, 0)
	defer store.Close()

	if store.conf.CacheEnabled() {
		t.Fatal("expected CacheEnabled() == false when CacheSize == 0")
	}

	data := bytes.Repeat([]byte{0x39}, blockSize)
	writeTestSlice(t, store, 630, data)

	vram, devPtr := tr.allocVRAM(blockSize)
	devBuf, err := store.RegisterDeviceBuffer(devPtr, blockSize)
	if err != nil {
		t.Fatalf("RegisterDeviceBuffer: %v", err)
	}
	defer store.UnregisterDeviceBuffer(devBuf)

	// Cold then warm GPU read must still hit xDS with only 1 storage GET.
	for pass := range 2 {
		clear(vram)
		if err := store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
			SliceID: 630, SliceLen: blockSize, SliceOff: 0, Len: blockSize, Dst: devBuf, DstOff: 0,
		}}); err != nil {
			t.Fatalf("pass %d ReadDeviceBatch: %v", pass, err)
		}
		if !bytes.Equal(vram, data) {
			t.Fatalf("pass %d data mismatch", pass)
		}
	}
	if got := cs.getCalls.Load(); got != 1 {
		t.Fatalf("expected 1 storage GET across cold+warm GPU reads, got %d", got)
	}
}

// blockingReader simulates an ObjectStorage response body that blocks until released,
// even after the outer WithTimeout has returned (reproducing P1-1 deterministically).
type blockingReader struct {
	started chan struct{}
	release chan struct{}
	done    chan struct{}
	fill    byte
	left    int
	once    sync.Once
}

func (r *blockingReader) Read(p []byte) (int, error) {
	r.once.Do(func() { close(r.started) })
	<-r.release
	if r.left <= 0 {
		return 0, io.EOF
	}
	n := min(len(p), r.left)
	for i := range n {
		p[i] = r.fill
	}
	r.left -= n
	return n, nil
}

func (r *blockingReader) Close() error {
	select {
	case <-r.done:
	default:
		close(r.done)
	}
	return nil
}

type blockingStorage struct {
	object.ObjectStorage
	mu      sync.Mutex
	blocker *blockingReader
}

func (s *blockingStorage) Get(ctx context.Context, key string, off, limit int64, getters ...object.AttrGetter) (io.ReadCloser, error) {
	s.mu.Lock()
	b := s.blocker
	s.blocker = nil
	s.mu.Unlock()
	if b != nil {
		return b, nil
	}
	return s.ObjectStorage.Get(ctx, key, off, limit, getters...)
}

// TestXDSDownloadTimeoutDoesNotCorruptReusedCPUBuffer reproduces P1-1:
// After a storage download times out, the timed-out CPU buffer must NOT be returned to cpuPool
// until the background io.ReadFull goroutine exits, preventing corruption of subsequent callers.
func TestXDSDownloadTimeoutDoesNotCorruptReusedCPUBuffer(t *testing.T) {
	for _, algo := range []string{"none", "lz4"} {
		t.Run(algo, func(t *testing.T) {
			const blockSize = 64 << 10
			baseStore, err := object.CreateStorage("mem", "", "", "", "")
			if err != nil {
				t.Fatalf("CreateStorage: %v", err)
			}
			bs := &blockingStorage{ObjectStorage: baseStore}
			conf := Config{
				BlockSize:      blockSize,
				Compress:       algo,
				CacheDir:       "memory",
				CacheSize:      0,
				XDSCacheSize:   256 << 10,
				CacheFullBlock: true,
				CacheEviction:  Eviction2Random,
				MaxUpload:      2,
				MaxDownload:    2,
				GetTimeout:     25 * time.Millisecond,
				PutTimeout:     5 * time.Second,
				BufferSize:     32 << 20,
			}
			conf.SelfCheck("test-p1-1")
			store := NewCachedStore(bs, conf, nil).(*cachedStore)
			tr := newFakeXDSTransport(256<<10, 4096, 2)
			xc, err := newXDSCacheWithTransport(tr, &conf)
			if err != nil {
				t.Fatalf("newXDSCacheWithTransport: %v", err)
			}
			store.xds = xc
			defer store.Close()

			br := &blockingReader{
				started: make(chan struct{}),
				release: make(chan struct{}),
				done:    make(chan struct{}),
				fill:    0xAA,
				left:    blockSize,
			}
			bs.mu.Lock()
			bs.blocker = br
			bs.mu.Unlock()

			_, devPtr := tr.allocVRAM(blockSize)
			devBuf, err := store.RegisterDeviceBuffer(devPtr, blockSize)
			if err != nil {
				t.Fatalf("RegisterDeviceBuffer: %v", err)
			}
			defer store.UnregisterDeviceBuffer(devBuf)

			// Trigger cold read that times out while br.Read is still blocked.
			err = store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
				SliceID: 701, SliceLen: blockSize, SliceOff: 0, Len: blockSize, Dst: devBuf, DstOff: 0,
			}})
			if err == nil {
				t.Fatal("expected timeout error from slow storage reader")
			}
			<-br.started

			// Borrow a CPU buffer now, fill with 0xBB, then release the old timed-out reader writing 0xAA.
			nextBuf, err := xc.acquireCPUBuf(context.Background())
			if err != nil {
				t.Fatalf("acquireCPUBuf after timeout: %v", err)
			}
			for i := range nextBuf.buf.Data {
				nextBuf.buf.Data[i] = 0xBB
			}
			close(br.release)
			<-br.done
			// Allow goroutine defer to finish releasing the old buffer.
			time.Sleep(15 * time.Millisecond)

			for i, b := range nextBuf.buf.Data[:blockSize] {
				if b != 0xBB {
					t.Fatalf("reused CPU buffer corrupted at byte %d: got 0x%02x, want 0xBB", i, b)
				}
			}
			nextBuf.release()
		})
	}
}

// TestXDSCPUHitAndConcurrentMissNoDeadlock reproduces P1-2:
// With 1 data slot and 2 CPU buffers, a CPU hit holding the only slot pin while 2 misses run
// concurrently must NOT deadlock; plus mixed CPU+GPU saturated concurrency and ctx cancellation.
func TestXDSCPUHitAndConcurrentMissNoDeadlock(t *testing.T) {
	const blockSize = 64 << 10
	// 1 blob of 192 KiB = 3 slots = 2 reserved (zero + staging) + EXACTLY 1 data slot!
	// MaxDownload = 2 => cpuPoolCap = 2.
	storage, err := object.CreateStorage("mem", "", "", "", "")
	if err != nil {
		t.Fatalf("CreateStorage: %v", err)
	}
	conf := Config{
		BlockSize:      blockSize,
		Compress:       "none",
		CacheDir:       "memory",
		CacheSize:      64 << 20,
		XDSCacheSize:   192 << 10,
		CacheFullBlock: true,
		CacheEviction:  Eviction2Random,
		MaxUpload:      4,
		MaxDownload:    2,
		GetTimeout:     5 * time.Second,
		PutTimeout:     5 * time.Second,
		BufferSize:     32 << 20,
	}
	conf.SelfCheck("test-p1-2")
	store := NewCachedStore(storage, conf, nil).(*cachedStore)
	tr := newFakeXDSTransport(192<<10, 4096, 1)
	xc, err := newXDSCacheWithTransport(tr, &conf)
	if err != nil {
		t.Fatalf("newXDSCacheWithTransport: %v", err)
	}
	store.xds = xc
	defer store.Close()

	data0 := bytes.Repeat([]byte{0x11}, blockSize)
	data1 := bytes.Repeat([]byte{0x22}, blockSize)
	data2 := bytes.Repeat([]byte{0x33}, blockSize)
	writeTestSlice(t, store, 800, data0)
	writeTestSlice(t, store, 801, data1)
	writeTestSlice(t, store, 802, data2)

	// Populate the sole data slot with slice 800.
	if err := store.FillCache(800, blockSize, nil); err != nil {
		t.Fatalf("FillCache 800: %v", err)
	}

	// Step 1: Unaligned CPU-staging reader pins the only data slot.
	key0 := xdsBlockKey{sliceID: 800, indx: 0}
	pinned0 := xc.pin(key0)
	if pinned0 == nil {
		t.Fatalf("xc.pin(%v) returned nil", key0)
	}

	// Step 2: Launch 2 concurrent misses (equal to cpuPoolCap) while slot 0 is pinned.
	missDone := make(chan error, 2)
	for _, sid := range []uint64{801, 802} {
		go func(id uint64) {
			vram, ptr := tr.allocVRAM(blockSize)
			dbuf, err := store.RegisterDeviceBuffer(ptr, blockSize)
			if err != nil {
				missDone <- err
				return
			}
			defer store.UnregisterDeviceBuffer(dbuf)
			err = store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
				SliceID: id, SliceLen: blockSize, SliceOff: 0, Len: blockSize, Dst: dbuf, DstOff: 0,
			}})
			if err == nil {
				want := data1
				if id == 802 {
					want = data2
				}
				if !bytes.Equal(vram, want) {
					err = errors.New("miss data mismatch")
				}
			}
			missDone <- err
		}(sid)
	}

	// Give the 2 misses time to enter acquireSlot().
	time.Sleep(20 * time.Millisecond)

	// Step 3: Verify cancelable wait works on a 3rd miss while slot is pinned.
	cctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	_, _, _, cerr := xc.acquireSlot(cctx)
	cancel()
	if !errors.Is(cerr, context.DeadlineExceeded) {
		t.Fatalf("expected context.DeadlineExceeded on pinned slot wait, got %v", cerr)
	}

	// Step 4: Pinned slot reader MUST still acquire a CPU buffer and complete readEntryCPU without deadlock!
	readDone := make(chan error, 1)
	go func() {
		buf := make([]byte, blockSize)
		q, rerr := xc.readEntryCPU(context.Background(), pinned0, 0, buf)
		if !q {
			xc.unpin(pinned0)
		}
		if rerr != nil || !bytes.Equal(buf, data0) {
			readDone <- errors.New("pinned readEntryCPU mismatch or error")
			return
		}
		readDone <- nil
	}()

	select {
	case err := <-readDone:
		if err != nil {
			t.Fatalf("pinned readEntryCPU failed: %v", err)
		}
	case <-time.After(2 * time.Second):
		xc.unpin(pinned0)
		t.Fatal("DEADLOCK: pinned reader blocked waiting for CPU buffer held by misses")
	}

	// Both concurrent misses must now complete cleanly.
	for i := range 2 {
		select {
		case err := <-missDone:
			if err != nil {
				t.Fatalf("miss %d failed: %v", i, err)
			}
		case <-time.After(2 * time.Second):
			t.Fatalf("miss %d hung after CPU hit released pin", i)
		}
	}

	// Step 5: Saturated mixed CPU + GPU concurrent stress on the 1-slot cache.
	var wg sync.WaitGroup
	errCh := make(chan error, 12)
	for wid := range 6 {
		wg.Go(func() {
			vram, ptr := tr.allocVRAM(blockSize)
			dbuf, err := store.RegisterDeviceBuffer(ptr, blockSize)
			if err != nil {
				errCh <- err
				return
			}
			defer store.UnregisterDeviceBuffer(dbuf)
			for i := range 10 {
				id := uint64(800 + (wid+i)%3)
				if err := store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
					SliceID: id, SliceLen: blockSize, SliceOff: 0, Len: blockSize, Dst: dbuf, DstOff: 0,
				}}); err != nil {
					errCh <- err
					return
				}
				_ = vram
			}
		})
		wg.Go(func() {
			for i := range 10 {
				id := uint64(800 + (wid+i+1)%3)
				p := NewOffPage(blockSize)
				_, err := store.NewReader(id, blockSize).ReadAt(context.Background(), p, 0)
				p.Release()
				if err != nil {
					errCh <- err
					return
				}
			}
		})
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("mixed CPU+GPU saturated stress error: %v", err)
	}
}

// TestXDSCloseWaitsForActiveCPUUsers verifies Boundary #4:
// cache.close() must NOT call FreeCPUBuffer while an active fillFn still holds a CPU buffer.
func TestXDSCloseWaitsForActiveCPUUsers(t *testing.T) {
	const blockSize = 64 << 10
	store, tr := newTestXDSCachedStore(t, "none", blockSize, 256<<10, 2)
	xc := store.xdsCache()

	inFill := make(chan struct{})
	releaseFill := make(chan struct{})
	fillDone := make(chan error, 1)
	go func() {
		_, err := xc.populateAndPin(context.Background(), xdsBlockKey{sliceID: 9901, indx: 0}, blockSize, func(_ context.Context, cbuf *xdsCPUBuf) error {
			close(inFill)
			<-releaseFill
			// Touch CPU buffer slice right before returning: must still be valid (not freed yet).
			cbuf.buf.Data[0] = 0x77
			return nil
		})
		fillDone <- err
	}()
	<-inFill

	closeDone := make(chan struct{})
	go func() {
		_ = store.Close()
		close(closeDone)
	}()

	time.Sleep(30 * time.Millisecond)
	if tr.freeCPUCalls.Load() != 0 {
		t.Fatalf("FreeCPUBuffer called %d times while fillFn still held CPU buffer", tr.freeCPUCalls.Load())
	}

	close(releaseFill)
	<-fillDone
	select {
	case <-closeDone:
	case <-time.After(2 * time.Second):
		t.Fatal("Close hung after active CPU user finished")
	}
	if tr.freeCPUCalls.Load() == 0 {
		t.Fatal("expected FreeCPUBuffer to be called after active CPU users finished")
	}
}

// TestXDSCrossStoreDeviceBufferRejected verifies Go-layer P1-5 ownership enforcement.
func TestXDSCrossStoreDeviceBufferRejected(t *testing.T) {
	const blockSize = 64 << 10
	storeA, _ := newTestXDSCachedStore(t, "none", blockSize, 256<<10, 2)
	defer storeA.Close()
	storeB, trB := newTestXDSCachedStore(t, "none", blockSize, 256<<10, 2)
	defer storeB.Close()

	writeTestSlice(t, storeA, 900, bytes.Repeat([]byte{0x42}, blockSize))
	_, ptrB := trB.allocVRAM(blockSize)
	bufB, err := storeB.RegisterDeviceBuffer(ptrB, blockSize)
	if err != nil {
		t.Fatalf("RegisterDeviceBuffer B: %v", err)
	}
	defer storeB.UnregisterDeviceBuffer(bufB)

	err = storeA.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
		SliceID: 900, SliceLen: blockSize, SliceOff: 0, Len: blockSize, Dst: bufB, DstOff: 0,
	}})
	if !errors.Is(err, syscall.EINVAL) {
		t.Fatalf("expected EINVAL when reading into foreign store DeviceBuffer, got %v", err)
	}
	if uerr := storeA.UnregisterDeviceBuffer(bufB); !errors.Is(uerr, syscall.EINVAL) {
		t.Fatalf("expected EINVAL when unregistering foreign store DeviceBuffer, got %v", uerr)
	}
}

// TestXDSQuarantineOnTimedOutDMA verifies timed-out CPU buffers are quarantined and never freed/reused.
func TestXDSQuarantineOnTimedOutDMA(t *testing.T) {
	const blockSize = 64 << 10
	store, tr := newTestXDSCachedStore(t, "none", blockSize, 256<<10, 2)
	xc := store.xdsCache()

	tr.mu.Lock()
	tr.failNextExec = true
	tr.mu.Unlock()

	_, err := xc.populateAndPin(context.Background(), xdsBlockKey{sliceID: 9902, indx: 0}, blockSize, func(_ context.Context, cbuf *xdsCPUBuf) error {
		clear(cbuf.buf.Data[:blockSize])
		return nil
	})
	if !errors.Is(err, xdsclient.ErrTimeout) {
		t.Fatalf("expected ErrTimeout, got %v", err)
	}

	// Count quarantined buffers before closing.
	quarantined := 0
	xc.cpuMu.Lock()
	totalCPUs := len(xc.cpuAll)
	for _, b := range xc.cpuAll {
		if b.quarantined.Load() {
			quarantined++
		}
	}
	xc.cpuMu.Unlock()
	if quarantined != 1 {
		t.Fatalf("expected 1 quarantined CPU buffer, got %d", quarantined)
	}

	_ = store.Close()
	if got := tr.freeCPUCalls.Load(); got != int64(totalCPUs-1) {
		t.Fatalf("expected FreeCPUBuffer to skip quarantined buffer (want %d frees, got %d)", totalCPUs-1, got)
	}
}

// TestXDSFaultWakesBlockedSlotAndCPUBufWaiters reproduces P1-2:
//  1. With 1 data slot, when miss #1 times out and quarantines the sole slot, a blocked miss #2
//     waiting in acquireSlot() must wake immediately with ErrTimeout (no hang, no external cancel).
//  2. When all CPU buffers are exhausted/quarantined, a blocked acquireCPUBuf() must wake
//     immediately upon session fault.
//  3. A multi-miss ReadDeviceBatch on a 1-slot cache must return promptly when miss #1 faults.
func TestXDSFaultWakesBlockedSlotAndCPUBufWaiters(t *testing.T) {
	const blockSize = 64 << 10
	newOneSlotStore := func() (*cachedStore, *fakeXDSTransport, *xdsCache) {
		storage, err := object.CreateStorage("mem", "", "", "", "")
		if err != nil {
			t.Fatalf("CreateStorage: %v", err)
		}
		conf := Config{
			BlockSize:      blockSize,
			Compress:       "none",
			CacheDir:       "memory",
			CacheSize:      0,
			XDSCacheSize:   192 << 10, // 3 slots = 2 reserved + 1 data slot
			CacheFullBlock: true,
			CacheEviction:  Eviction2Random,
			MaxUpload:      4,
			MaxDownload:    2, // cpuPoolCap = 2
			GetTimeout:     5 * time.Second,
			PutTimeout:     5 * time.Second,
			BufferSize:     32 << 20,
		}
		conf.SelfCheck("test-p1-2-fault")
		s := NewCachedStore(storage, conf, nil).(*cachedStore)
		tr := newFakeXDSTransport(192<<10, 4096, 1)
		xc, err := newXDSCacheWithTransport(tr, &conf)
		if err != nil {
			t.Fatalf("newXDSCacheWithTransport: %v", err)
		}
		s.xds = xc
		return s, tr, xc
	}

	// Case A: 1 data slot quarantined by miss #1 timeout wakes miss #2 sleeping in acquireSlot().
	t.Run("slot_waiter_wakes_on_fault", func(t *testing.T) {
		store, tr, xc := newOneSlotStore()
		defer store.Close()

		inFill := make(chan struct{})
		releaseFill := make(chan struct{})
		err1Ch := make(chan error, 1)
		go func() {
			_, err := xc.populateAndPin(context.Background(), xdsBlockKey{sliceID: 9911, indx: 0}, blockSize, func(_ context.Context, cbuf *xdsCPUBuf) error {
				close(inFill)
				<-releaseFill
				clear(cbuf.buf.Data[:blockSize])
				return nil
			})
			err1Ch <- err
		}()
		<-inFill

		// Miss #2 blocks in acquireSlot() because the sole data slot is held by miss #1.
		err2Ch := make(chan error, 1)
		go func() {
			_, err := xc.populateAndPin(context.Background(), xdsBlockKey{sliceID: 9912, indx: 0}, blockSize, func(_ context.Context, cbuf *xdsCPUBuf) error {
				clear(cbuf.buf.Data[:blockSize])
				return nil
			})
			err2Ch <- err
		}()
		time.Sleep(20 * time.Millisecond)

		// Now inject DMA timeout on miss #1's OpWrite (quarantines the sole slot!).
		tr.mu.Lock()
		tr.failNextExec = true
		tr.mu.Unlock()
		close(releaseFill)

		for i, ch := range []chan error{err1Ch, err2Ch} {
			select {
			case err := <-ch:
				if !errors.Is(err, xdsclient.ErrTimeout) {
					t.Fatalf("miss %d expected ErrTimeout, got %v", i+1, err)
				}
			case <-time.After(2 * time.Second):
				t.Fatalf("miss %d hung permanently after sole slot was quarantined on fault", i+1)
			}
		}
	})

	// Case B: All CPU buffers held/quarantined -> blocked acquireCPUBuf() wakes on session fault.
	t.Run("cpubuf_waiter_wakes_on_fault", func(t *testing.T) {
		store, tr, xc := newOneSlotStore()
		defer store.Close()

		b1, err := xc.acquireCPUBuf(context.Background())
		if err != nil {
			t.Fatalf("acquire b1: %v", err)
		}
		b2, err := xc.acquireCPUBuf(context.Background())
		if err != nil {
			t.Fatalf("acquire b2: %v", err)
		}

		waitErrCh := make(chan error, 1)
		go func() {
			_, err := xc.acquireCPUBuf(context.Background())
			waitErrCh <- err
		}()
		time.Sleep(20 * time.Millisecond)

		// Quarantine both CPU buffers and fault the session without returning any buffer to cpuPool.
		b1.quarantine()
		b2.quarantine()
		tr.triggerFault(xdsclient.ErrTimeout)
		b1.release()
		b2.release()

		select {
		case err := <-waitErrCh:
			if !errors.Is(err, xdsclient.ErrTimeout) {
				t.Fatalf("expected ErrTimeout for blocked acquireCPUBuf, got %v", err)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("acquireCPUBuf hung permanently when all CPU buffers were quarantined on fault")
		}
	})

	// Case C: Multi-miss ReadDeviceBatch cancels blocked peer workers and returns promptly on fault.
	t.Run("batch_cancels_peer_workers_on_fault", func(t *testing.T) {
		store, tr, _ := newOneSlotStore()
		defer store.Close()

		writeTestSlice(t, store, 950, bytes.Repeat([]byte{0x12}, blockSize))
		writeTestSlice(t, store, 951, bytes.Repeat([]byte{0x34}, blockSize))
		_, ptr := tr.allocVRAM(2 * blockSize)
		dbuf, err := store.RegisterDeviceBuffer(ptr, 2*blockSize)
		if err != nil {
			t.Fatalf("RegisterDeviceBuffer: %v", err)
		}
		defer store.UnregisterDeviceBuffer(dbuf)

		tr.mu.Lock()
		tr.failNextExec = true
		tr.mu.Unlock()

		done := make(chan error, 1)
		go func() {
			done <- store.ReadDeviceBatch(context.Background(), []DeviceReadReq{
				{SliceID: 950, SliceLen: blockSize, SliceOff: 0, Len: blockSize, Dst: dbuf, DstOff: 0},
				{SliceID: 951, SliceLen: blockSize, SliceOff: 0, Len: blockSize, Dst: dbuf, DstOff: blockSize},
			})
		}()
		select {
		case err := <-done:
			if !errors.Is(err, xdsclient.ErrTimeout) {
				t.Fatalf("expected ErrTimeout from ReadDeviceBatch, got %v", err)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("ReadDeviceBatch hung in wg.Wait after first worker faulted")
		}
	})
}

// TestXDSColdMissTwoPhaseWaveAndHighConcurrency verifies Optimization #4:
//  1. On a normal-sized cache, cold misses run in two-phase waves (Phase 1 writes -> Phase 2
//     single batched P2P read), producing exact data and bounded ExecOps calls.
//  2. Under heavy multi-caller contention on a small 14-slot cache, non-blocking waveBudget
//     falls back gracefully to W=1 streaming with zero deadlocks and exact data integrity.
func TestXDSColdMissTwoPhaseWaveAndHighConcurrency(t *testing.T) {
	const blockSize = 64 << 10
	// 4 blobs * 16 slots = 64 total slots -> reserved=2, dataSlots=62, waveBudget=31.
	store, tr := newTestXDSCachedStore(t, "none", blockSize, 1024<<10, 4)
	defer store.Close()

	if store.xds.waveBudget != 31 {
		t.Fatalf("unexpected waveBudget=%d want=31", store.xds.waveBudget)
	}

	const numBlocks = 16
	payload := make([]byte, numBlocks*blockSize)
	rand.New(rand.NewSource(404)).Read(payload)
	writeTestSlice(t, store, 1100, payload)

	vram, devPtr := tr.allocVRAM(len(payload))
	devBuf, err := store.RegisterDeviceBuffer(devPtr, uint64(len(vram)))
	if err != nil {
		t.Fatalf("RegisterDeviceBuffer: %v", err)
	}
	defer store.UnregisterDeviceBuffer(devBuf)

	// Cold read of 16 blocks: 16 OpWrite calls + 1 batched Phase-2 OpRead call = 17 ExecOps total
	// (instead of 32 ExecOps under interleaved 1-by-1 OpWrite+OpRead).
	beforeCalls := tr.execCalls.Load()
	if err := store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
		SliceID: 1100, SliceLen: len(payload), SliceOff: 0, Len: len(payload), Dst: devBuf, DstOff: 0,
	}}); err != nil {
		t.Fatalf("cold two-phase ReadDeviceBatch: %v", err)
	}
	if !bytes.Equal(vram, payload) {
		t.Fatal("cold two-phase read data mismatch")
	}
	if got := tr.execCalls.Load() - beforeCalls; got != numBlocks+1 {
		t.Fatalf("expected %d ExecOps calls (16 writes + 1 batched read wave), got %d", numBlocks+1, got)
	}

	// Small 14-slot cache (1 blob = 16 slots = 2 reserved + 14 data slots, waveBudget = 7)
	// with 8 concurrent workers reading 24 distinct blocks must never deadlock.
	smallStore, smallTr := newTestXDSCachedStore(t, "none", blockSize, 1024<<10, 1)
	defer smallStore.Close()
	smallTr.ioDelay = 30 * time.Microsecond

	const nSlices = 24
	expected := make([][]byte, nSlices)
	for i := range nSlices {
		d := bytes.Repeat([]byte{byte(i + 7), byte(i ^ 0xA3)}, blockSize/2)
		expected[i] = d
		writeTestSlice(t, smallStore, uint64(1200+i), d)
	}

	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for wid := range 8 {
		wg.Go(func() {
			bufMem, ptr := smallTr.allocVRAM(4 * blockSize)
			db, err := smallStore.RegisterDeviceBuffer(ptr, uint64(len(bufMem)))
			if err != nil {
				errCh <- err
				return
			}
			defer smallStore.UnregisterDeviceBuffer(db)
			for iter := range 10 {
				reqs := make([]DeviceReadReq, 4)
				for j := range 4 {
					sid := (wid*3 + iter + j) % nSlices
					reqs[j] = DeviceReadReq{
						SliceID: uint64(1200 + sid), SliceLen: blockSize, SliceOff: 0, Len: blockSize,
						Dst: db, DstOff: uint64(j * blockSize),
					}
				}
				if err := smallStore.ReadDeviceBatch(context.Background(), reqs); err != nil {
					errCh <- err
					return
				}
				for j := range 4 {
					sid := (wid*3 + iter + j) % nSlices
					if !bytes.Equal(bufMem[j*blockSize:(j+1)*blockSize], expected[sid]) {
						errCh <- errors.New("high-concurrency wave data mismatch")
						return
					}
				}
			}
		})
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("wave concurrency stress error: %v", err)
	}
}

// TestXDSUnalignedZeroGCStagingAndSentinels verifies coalesced, cross-block, zero-GC
// single-slot unaligned staging (including non-4K safetensors offsets and head/tail RMW sentinels)
// with zero data corruption and exact sentinel preservation.
func TestXDSUnalignedZeroGCStagingAndSentinels(t *testing.T) {
	const blockSize = 64 << 10
	// 4 blobs * 16 slots = 64 slots -> 2 reserved (zero + staging), 62 data slots.
	store, tr := newTestXDSCachedStore(t, "none", blockSize, 1024<<10, 4)
	defer store.Close()

	// 8 blocks = 512 KiB shard payload.
	payload := make([]byte, 8*blockSize)
	rand.New(rand.NewSource(14335)).Read(payload)
	writeTestSlice(t, store, 1300, payload)

	const vramSize = 512 << 10
	vram, devPtr := tr.allocVRAM(vramSize)
	for i := range vram {
		vram[i] = 0xD7
	}
	devBuf, err := store.RegisterDeviceBuffer(devPtr, vramSize)
	if err != nil {
		t.Fatalf("RegisterDeviceBuffer: %v", err)
	}
	defer store.UnregisterDeviceBuffer(devBuf)

	// 1. Contiguous non-4K safetensors-style batch (file_off = 14335, 12 tensors summing to 384 KiB,
	//    spanning 6 block boundaries and multiple staging waves).
	const baseOff = 14335
	sizes := []int{8 << 10, 12 << 10, 16 << 10, 24 << 10, 32 << 10, 40 << 10, 48 << 10, 56 << 10, 64 << 10, 32 << 10, 28 << 10, 24 << 10}
	reqs := make([]DeviceReadReq, len(sizes))
	var cur int
	for i, sz := range sizes {
		reqs[i] = DeviceReadReq{
			SliceID:  1300,
			SliceLen: len(payload),
			SliceOff: baseOff + cur,
			Len:      sz,
			Dst:      devBuf,
			DstOff:   uint64(4096 + cur),
		}
		cur += sz
	}
	if err := store.ReadDeviceBatch(context.Background(), reqs); err != nil {
		t.Fatalf("unaligned safetensors batch failed: %v", err)
	}
	if !bytes.Equal(vram[4096:4096+cur], payload[baseOff:baseOff+cur]) {
		t.Fatal("unaligned safetensors batch payload mismatch")
	}
	if !bytes.Equal(vram[:4096], bytes.Repeat([]byte{0xD7}, 4096)) ||
		!bytes.Equal(vram[4096+cur:], bytes.Repeat([]byte{0xD7}, vramSize-4096-cur)) {
		t.Fatal("unaligned safetensors batch corrupted adjacent VRAM sentinels")
	}

	// 2. Scattered non-contiguous unaligned requests + unaligned dst head/tail RMW in same batch.
	for i := range vram {
		vram[i] = 0xE3
	}
	scatterReqs := []DeviceReadReq{
		// Crosses block 0->1 boundary, aligned dst, unaligned src
		{SliceID: 1300, SliceLen: len(payload), SliceOff: blockSize - 1000, Len: 56 << 10, Dst: devBuf, DstOff: 0},
		// Crosses block 2->3 boundary, aligned dst, unaligned src
		{SliceID: 1300, SliceLen: len(payload), SliceOff: 2*blockSize - 333, Len: 48 << 10, Dst: devBuf, DstOff: 128 << 10},
		// Both dst and src unaligned (head RMW + aligned middle + tail RMW)
		{SliceID: 1300, SliceLen: len(payload), SliceOff: 3*blockSize + 777, Len: 77777, Dst: devBuf, DstOff: 256*1024 + 513},
	}
	if err := store.ReadDeviceBatch(context.Background(), scatterReqs); err != nil {
		t.Fatalf("scattered unaligned + RMW batch failed: %v", err)
	}
	for _, r := range scatterReqs {
		if !bytes.Equal(vram[r.DstOff:r.DstOff+uint64(r.Len)], payload[r.SliceOff:r.SliceOff+r.Len]) {
			t.Fatalf("scattered req off=%d len=%d dst=%d mismatch", r.SliceOff, r.Len, r.DstOff)
		}
	}
	if vram[256*1024+512] != 0xE3 || vram[256*1024+513+77777] != 0xE3 {
		t.Fatal("scattered RMW corrupted sentinel byte")
	}
}

func TestXDSSparseStripingAndUnsortedOpReadVCoalescing(t *testing.T) {
	const (
		blockSize = 256 << 10
		ioUnit    = 4 << 10
	)
	store, tr := newTestXDSCachedStore(t, "none", blockSize, 1<<20, 4)
	defer store.Close()

	payload := make([]byte, blockSize)
	for i := range payload {
		payload[i] = byte((i*29 + i/4096) ^ 0x4C)
	}
	writeTestSlice(t, store, 2001, payload)

	vram, devPtr := tr.allocVRAM(512 << 10)
	for i := range vram {
		vram[i] = 0xAA
	}
	devBuf, err := store.RegisterDeviceBuffer(devPtr, uint64(len(vram)))
	if err != nil {
		t.Fatalf("RegisterDeviceBuffer: %v", err)
	}
	defer store.UnregisterDeviceBuffer(devBuf)

	// 1. 32 scattered 4 KiB sparse (SliceID==0) reads must stripe across zeroSlot and coalesce into 1 OpReadV.
	var sparseReqs []DeviceReadReq
	for i := range 32 {
		sparseReqs = append(sparseReqs, DeviceReadReq{
			SliceID: 0, Len: ioUnit, Dst: devBuf, DstOff: uint64(i*2) * ioUnit,
		})
	}
	tr.mu.Lock()
	tr.recordedOps = nil
	tr.mu.Unlock()
	if err := store.ReadDeviceBatch(context.Background(), sparseReqs); err != nil {
		t.Fatalf("sparse batch failed: %v", err)
	}
	tr.mu.Lock()
	sparseOps := append([]xdsclient.IOOp(nil), tr.recordedOps...)
	tr.mu.Unlock()
	if len(sparseOps) != 1 || sparseOps[0].Kind != xdsclient.OpReadV || len(sparseOps[0].Slices) != 32 {
		t.Fatalf("expected 32 scattered sparse reads to coalesce into 1 OpReadV(32 slices), got %d ops (%+v)", len(sparseOps), sparseOps)
	}
	zeros := make([]byte, ioUnit)
	sentinels := bytes.Repeat([]byte{0xAA}, ioUnit)
	for i := range 32 {
		off := uint64(i*2) * ioUnit
		if !bytes.Equal(vram[off:off+ioUnit], zeros) {
			t.Fatalf("sparse page %d not zero-filled", i)
		}
		if !bytes.Equal(vram[off+ioUnit:off+2*ioUnit], sentinels) {
			t.Fatalf("sparse page %d corrupted adjacent sentinel", i)
		}
	}

	// 2. Warm block 2001, then submit 32 SHUFFLED 4 KiB KV-cache pages -> must sort & coalesce into 1 OpReadV.
	if err := store.ReadDeviceBatch(context.Background(), []DeviceReadReq{
		{SliceID: 2001, SliceLen: blockSize, SliceOff: 0, Len: blockSize, Dst: devBuf, DstOff: 0},
	}); err != nil {
		t.Fatalf("warm block 2001: %v", err)
	}
	order := []int{17, 3, 29, 0, 14, 22, 8, 31, 1, 25, 11, 6, 19, 28, 4, 12,
		27, 9, 20, 2, 15, 30, 7, 24, 13, 5, 18, 26, 10, 21, 16, 23}
	var kvReqs []DeviceReadReq
	for i, blkPage := range order {
		kvReqs = append(kvReqs, DeviceReadReq{
			SliceID:  2001,
			SliceLen: blockSize,
			SliceOff: blkPage * ioUnit,
			Len:      ioUnit,
			Dst:      devBuf,
			DstOff:   uint64(i*2) * ioUnit,
		})
	}
	tr.mu.Lock()
	tr.recordedOps = nil
	tr.mu.Unlock()
	if err := store.ReadDeviceBatch(context.Background(), kvReqs); err != nil {
		t.Fatalf("unsorted KV batch failed: %v", err)
	}
	tr.mu.Lock()
	kvOps := append([]xdsclient.IOOp(nil), tr.recordedOps...)
	tr.mu.Unlock()
	if len(kvOps) != 1 || kvOps[0].Kind != xdsclient.OpReadV || len(kvOps[0].Slices) != 32 {
		t.Fatalf("expected 32 shuffled same-block KV reads to sort & coalesce into 1 OpReadV(32 slices), got %d ops", len(kvOps))
	}
	for i, blkPage := range order {
		dstOff := uint64(i*2) * ioUnit
		srcOff := blkPage * ioUnit
		if !bytes.Equal(vram[dstOff:dstOff+ioUnit], payload[srcOff:srcOff+ioUnit]) {
			t.Fatalf("unsorted KV page %d (src=%d) data mismatch", i, blkPage)
		}
	}
}

func TestXDSBatchedRMWParallelColdUnalignedAndCPUPoolCapFallback(t *testing.T) {
	const (
		blockSize = 256 << 10
		ioUnit    = 4 << 10
		totalSize = 4 * blockSize // 1 MiB = 4 blocks
	)
	store, tr := newTestXDSCachedStore(t, "none", blockSize, 2<<20, 4)
	defer store.Close()
	xc := store.xdsCache()

	payload := make([]byte, totalSize)
	for i := range payload {
		payload[i] = byte((i*37 + i/512) ^ 0x91)
	}
	writeTestSlice(t, store, 2002, payload)

	vram, devPtr := tr.allocVRAM(2 << 20)
	for i := range vram {
		vram[i] = 0xD7
	}
	devBuf, err := store.RegisterDeviceBuffer(devPtr, uint64(len(vram)))
	if err != nil {
		t.Fatalf("RegisterDeviceBuffer: %v", err)
	}
	defer store.UnregisterDeviceBuffer(devBuf)

	// 1. Cold unaligned safetensors spanning all 4 blocks exercises concurrent pinOrPopulateBlocks.
	var unalReqs []DeviceReadReq
	for i := range 8 {
		unalReqs = append(unalReqs, DeviceReadReq{
			SliceID:  2002,
			SliceLen: totalSize,
			SliceOff: 1337 + i*(120<<10),
			Len:      120 << 10,
			Dst:      devBuf,
			DstOff:   uint64(i) * (120 << 10),
		})
	}
	if err := store.ReadDeviceBatch(context.Background(), unalReqs); err != nil {
		t.Fatalf("cold unaligned batch failed: %v", err)
	}
	for _, r := range unalReqs {
		if !bytes.Equal(vram[r.DstOff:r.DstOff+uint64(r.Len)], payload[r.SliceOff:r.SliceOff+r.Len]) {
			t.Fatalf("cold unaligned off=%d mismatch", r.SliceOff)
		}
	}

	// 2. 32 non-4K-length tail RMWs (block already warm): must batch into <=4 ExecOps (not 32*5=160!).
	for i := range vram {
		vram[i] = 0xD7
	}
	var tailReqs []DeviceReadReq
	for i := range 32 {
		// 6144 B = 4096 B aligned + 2048 B tail RMW, spaced every 8 KiB so tails touch distinct 4K sectors.
		off := i * (8 << 10)
		tailReqs = append(tailReqs, DeviceReadReq{
			SliceID:  2002,
			SliceLen: totalSize,
			SliceOff: off,
			Len:      6144,
			Dst:      devBuf,
			DstOff:   uint64(off),
		})
	}
	beforeExec := tr.execCalls.Load()
	if err := store.ReadDeviceBatch(context.Background(), tailReqs); err != nil {
		t.Fatalf("batched tail RMW failed: %v", err)
	}
	execDelta := tr.execCalls.Load() - beforeExec
	// 1 ExecOps for aligned middle + 4 ExecOps for all 32 batched tail RMWs = 5 total!
	if execDelta > 8 {
		t.Fatalf("expected batched tail RMW to use <=8 ExecOps, got %d", execDelta)
	}
	for _, r := range tailReqs {
		if !bytes.Equal(vram[r.DstOff:r.DstOff+uint64(r.Len)], payload[r.SliceOff:r.SliceOff+r.Len]) {
			t.Fatalf("tail RMW off=%d data mismatch", r.SliceOff)
		}
		// Sentinel bytes right after 6144 up to 8192 must remain untouched 0xD7!
		for b := r.DstOff + 6144; b < r.DstOff+8192; b++ {
			if vram[b] != 0xD7 {
				t.Fatalf("tail RMW corrupted sentinel at %d: got 0x%02x", b, vram[b])
			}
		}
	}

	// 3. Tightly packed non-4K tensors starting at dstOff=513 (interior boundary sectors have full 4K coverage!).
	for i := range vram {
		vram[i] = 0xE5
	}
	var packedReqs []DeviceReadReq
	var foff, doff = 777, uint64(513)
	for i := range 16 {
		sz := 6144 + (i%3)*512
		packedReqs = append(packedReqs, DeviceReadReq{
			SliceID:  2002,
			SliceLen: totalSize,
			SliceOff: foff,
			Len:      sz,
			Dst:      devBuf,
			DstOff:   doff,
		})
		foff += sz
		doff += uint64(sz)
	}
	if err := store.ReadDeviceBatch(context.Background(), packedReqs); err != nil {
		t.Fatalf("packed non-4K RMW batch failed: %v", err)
	}
	for i, r := range packedReqs {
		if !bytes.Equal(vram[r.DstOff:r.DstOff+uint64(r.Len)], payload[r.SliceOff:r.SliceOff+r.Len]) {
			t.Fatalf("packed non-4K req %d mismatch", i)
		}
	}
	if vram[512] != 0xE5 || vram[doff] != 0xE5 {
		t.Fatalf("packed non-4K RMW corrupted outer sentinels: pre=0x%02x post=0x%02x", vram[512], vram[doff])
	}

	// 4. Graceful AllocCPUBuffer ENOMEM fallback: cap cpuAllocLimit and wait on returned buffer instead of failing.
	tr.mu.Lock()
	tr.allocErr = syscall.ENOMEM
	tr.mu.Unlock()
	// Borrow all currently allocated CPU buffers (defaultXDSPrealloc=4).
	xc.cpuMu.Lock()
	existing := len(xc.cpuAll)
	xc.cpuMu.Unlock()
	held := make([]*xdsCPUBuf, 0, existing)
	for i := range existing {
		b, err := xc.acquireCPUBuf(context.Background())
		if err != nil {
			t.Fatalf("acquire existing cbuf %d: %v", i, err)
		}
		held = append(held, b)
	}
	waitDone := make(chan error, 1)
	go func() {
		b, err := xc.acquireCPUBuf(context.Background())
		if err == nil {
			b.release()
		}
		waitDone <- err
	}()
	time.Sleep(15 * time.Millisecond)
	held[0].release()
	if err := <-waitDone; err != nil {
		t.Fatalf("expected graceful cpuPool wait on ENOMEM fallback, got %v", err)
	}
	for i := 1; i < len(held); i++ {
		held[i].release()
	}
}

// TestXDSConcurrentAndAliasedRMWPreservesAllUpdates reproduces P1 #1:
// Non-overlapping sub-sector RMW reads targeting the same physical VRAM sector via either
// aliased DeviceBuffer registrations in one batch or concurrent callers/stores must NEVER lose updates.
func TestXDSConcurrentAndAliasedRMWPreservesAllUpdates(t *testing.T) {
	const blockSize = 64 << 10
	const ioUnit = 4096

	t.Run("same_batch_aliased_registrations", func(t *testing.T) {
		store, tr := newTestXDSCachedStore(t, "none", blockSize, 1024<<10, 2)
		defer store.Close()

		vram, devPtr := tr.allocVRAM(2 * ioUnit)
		for i := range vram {
			vram[i] = 0xA7
		}
		bufA, err := store.RegisterDeviceBuffer(devPtr, 2*ioUnit)
		if err != nil {
			t.Fatalf("register bufA: %v", err)
		}
		defer store.UnregisterDeviceBuffer(bufA)
		bufB, err := store.RegisterDeviceBuffer(devPtr, 2*ioUnit)
		if err != nil {
			t.Fatalf("register bufB: %v", err)
		}
		defer store.UnregisterDeviceBuffer(bufB)

		// Single batch updating [0,100) via bufA and [100,200) via aliased bufB on the same sector.
		reqs := []DeviceReadReq{
			{SliceID: 0, Len: 100, Dst: bufA, DstOff: 0},
			{SliceID: 0, Len: 100, Dst: bufB, DstOff: 100},
		}
		if err := store.ReadDeviceBatch(context.Background(), reqs); err != nil {
			t.Fatalf("aliased batch RMW failed: %v", err)
		}
		for i := range 200 {
			if vram[i] != 0 {
				t.Fatalf("aliased batch lost update at byte %d: got 0x%02x want 0x00", i, vram[i])
			}
		}
		for i := 200; i < ioUnit; i++ {
			if vram[i] != 0xA7 {
				t.Fatalf("aliased batch corrupted sentinel at byte %d: got 0x%02x want 0xA7", i, vram[i])
			}
		}
	})

	t.Run("same_batch_subsector_shifted_alias", func(t *testing.T) {
		store, tr := newTestXDSCachedStore(t, "none", blockSize, 1024<<10, 2)
		defer store.Close()

		vram, devPtr := tr.allocVRAM(2 * ioUnit)
		for i := range vram {
			vram[i] = 0xA7
		}
		bufA, err := store.RegisterDeviceBuffer(devPtr, 2*ioUnit)
		if err != nil {
			t.Fatalf("register bufA: %v", err)
		}
		defer store.UnregisterDeviceBuffer(bufA)
		// bufB starts at devPtr+512 so its sector [0,4096) overlaps bufA's sector [0,4096).
		bufB, err := store.RegisterDeviceBuffer(devPtr+512, ioUnit)
		if err != nil {
			t.Fatalf("register bufB: %v", err)
		}
		defer store.UnregisterDeviceBuffer(bufB)

		reqs := []DeviceReadReq{
			{SliceID: 0, Len: 100, Dst: bufA, DstOff: 0},
			{SliceID: 0, Len: 100, Dst: bufB, DstOff: 100}, // physical [612, 712)
		}
		if err := store.ReadDeviceBatch(context.Background(), reqs); err != nil {
			t.Fatalf("shifted alias batch RMW failed: %v", err)
		}
		for i := range 100 {
			if vram[i] != 0 {
				t.Fatalf("shifted alias lost bufA update at %d: got 0x%02x", i, vram[i])
			}
		}
		for i := 612; i < 712; i++ {
			if vram[i] != 0 {
				t.Fatalf("shifted alias lost bufB update at %d: got 0x%02x", i, vram[i])
			}
		}
		if vram[100] != 0xA7 || vram[611] != 0xA7 || vram[712] != 0xA7 {
			t.Fatalf("shifted alias corrupted sentinel bytes")
		}
	})

	t.Run("concurrent_cross_store_same_sector", func(t *testing.T) {
		tr := newFakeXDSTransport(1024<<10, ioUnit, 8)
		tr.ioDelay = 5 * time.Millisecond
		makeStore := func() *cachedStore {
			obj, err := object.CreateStorage("mem", "", "", "", "")
			if err != nil {
				t.Fatalf("create mem storage: %v", err)
			}
			cfg := Config{
				BlockSize:     blockSize,
				Compress:      "none",
				MaxDownload:   4,
				GetTimeout:    5 * time.Second,
				BufferSize:    32 << 20,
				CacheDir:      "memory",
				CacheSize:     0,
				CacheEviction: Eviction2Random,
				XDSCacheSize:  4 * (1024 << 10),
			}
			cfg.SelfCheck("test-rmw-concurrent")
			st := NewCachedStore(obj, cfg, nil).(*cachedStore)
			cfg.XDSService = "fake"
			xc, err := newXDSCacheWithTransport(tr, &cfg)
			if err != nil {
				t.Fatalf("newXDSCacheWithTransport: %v", err)
			}
			st.xds = xc
			return st
		}
		s1 := makeStore()
		defer s1.Close()
		s2 := makeStore()
		defer s2.Close()

		vram, devPtr := tr.allocVRAM(ioUnit)
		for i := range vram {
			vram[i] = 0xA7
		}
		b1, err := s1.RegisterDeviceBuffer(devPtr, ioUnit)
		if err != nil {
			t.Fatalf("register b1: %v", err)
		}
		defer s1.UnregisterDeviceBuffer(b1)
		b2, err := s2.RegisterDeviceBuffer(devPtr, ioUnit)
		if err != nil {
			t.Fatalf("register b2: %v", err)
		}
		defer s2.UnregisterDeviceBuffer(b2)

		var wg sync.WaitGroup
		errCh := make(chan error, 2)
		wg.Go(func() {
			errCh <- s1.ReadDeviceBatch(context.Background(), []DeviceReadReq{{SliceID: 0, Len: 100, Dst: b1, DstOff: 0}})
		})
		wg.Go(func() {
			errCh <- s2.ReadDeviceBatch(context.Background(), []DeviceReadReq{{SliceID: 0, Len: 100, Dst: b2, DstOff: 100}})
		})
		wg.Wait()
		close(errCh)
		for err := range errCh {
			if err != nil {
				t.Fatalf("concurrent RMW error: %v", err)
			}
		}
		for i := range 200 {
			if vram[i] != 0 {
				t.Fatalf("concurrent RMW lost update at byte %d: got 0x%02x want 0x00", i, vram[i])
			}
		}
		for i := 200; i < ioUnit; i++ {
			if vram[i] != 0xA7 {
				t.Fatalf("concurrent RMW corrupted sentinel at byte %d: got 0x%02x want 0xA7", i, vram[i])
			}
		}
	})

	// 4. Deterministic P1 regression: shifted alias RMW [P+512, P+4608) updating 1 byte at P+4096
	//    racing against a non-overlapping concurrent aligned read updating [P, P+4096).
	//    Covers both batched RMW (execRMWBatch) and serial RMW (writeDeviceSubSectorRMW).
	for _, serialRMW := range []bool{false, true} {
		name := "concurrent_aligned_read_vs_shifted_alias_rmw_batch"
		if serialRMW {
			name = "concurrent_aligned_read_vs_shifted_alias_rmw_serial"
		}
		t.Run(name, func(t *testing.T) {
			store, tr := newTestXDSCachedStore(t, "none", blockSize, 1024<<10, 4)
			defer store.Close()

			payloadB := bytes.Repeat([]byte{0x55}, blockSize)
			writeTestSlice(t, store, 2005, payloadB)

			vram, basePtr := tr.allocVRAM(2 * ioUnit)
			for i := range vram {
				vram[i] = 0xA7
			}
			bufA, err := store.RegisterDeviceBuffer(basePtr, 2*ioUnit)
			if err != nil {
				t.Fatalf("register bufA: %v", err)
			}
			defer store.UnregisterDeviceBuffer(bufA)
			bufB, err := store.RegisterDeviceBuffer(basePtr+512, ioUnit)
			if err != nil {
				t.Fatalf("register bufB: %v", err)
			}
			defer store.UnregisterDeviceBuffer(bufB)

			// Warm slice 2005 into xDS cache so RMW enters its save/patch/writeback immediately.
			warmVRAM, warmPtr := tr.allocVRAM(blockSize)
			warmBuf, err := store.RegisterDeviceBuffer(warmPtr, blockSize)
			if err != nil {
				t.Fatalf("register warmBuf: %v", err)
			}
			defer store.UnregisterDeviceBuffer(warmBuf)
			if err := store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
				SliceID: 2005, SliceLen: blockSize, SliceOff: 0, Len: blockSize, Dst: warmBuf, DstOff: 0,
			}}); err != nil {
				t.Fatalf("warm read: %v", err)
			}
			_ = warmVRAM

			rmwSaved := make(chan struct{}, 1)
			var once sync.Once
			tr.mu.Lock()
			tr.onAfterExec = func(ops []xdsclient.IOOp) {
				if len(ops) > 0 && ops[0].Kind == xdsclient.OpWrite && ops[0].BufferRef == bufB.Ref {
					once.Do(func() { close(rmwSaved) })
					// Pause mid-RMW (after saving [P+512, P+4608) and before writeback).
					// Without unified physical-range RWMutex, bufA's aligned read runs here and
					// gets silently clobbered when bufB writes back old 0xA7 bytes!
					time.Sleep(20 * time.Millisecond)
				}
			}
			tr.mu.Unlock()
			defer func() {
				tr.mu.Lock()
				tr.onAfterExec = nil
				tr.mu.Unlock()
			}()

			errCh := make(chan error, 2)
			var wg sync.WaitGroup
			wg.Go(func() {
				if serialRMW {
					errCh <- store.xds.writeDeviceSubSectorRMW(context.Background(), bufB, 3584, []byte{0x55})
				} else {
					errCh <- store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
						SliceID: 2005, SliceLen: blockSize, SliceOff: 0, Len: 1, Dst: bufB, DstOff: 3584,
					}})
				}
			})

			// Wait until B has saved its old sector snapshot into staging, then fire A's aligned read.
			<-rmwSaved
			wg.Go(func() {
				errCh <- store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
					SliceID: 0, Len: ioUnit, Dst: bufA, DstOff: 0,
				}})
			})

			wg.Wait()
			close(errCh)
			for err := range errCh {
				if err != nil {
					t.Fatalf("concurrent aligned vs shifted RMW failed: %v", err)
				}
			}
			for i := range ioUnit {
				if vram[i] != 0 {
					t.Fatalf("byte %d = 0x%02x, want 0x00 (shifted RMW clobbered aligned read!)", i, vram[i])
				}
			}
			if vram[ioUnit] != 0x55 {
				t.Fatalf("byte %d = 0x%02x, want 0x55 (RMW update lost)", ioUnit, vram[ioUnit])
			}
			for i := ioUnit + 1; i < 2*ioUnit; i++ {
				if vram[i] != 0xA7 {
					t.Fatalf("sentinel byte %d = 0x%02x, want 0xA7", i, vram[i])
				}
			}
		})
	}
}

// TestXDSCanceledColdReadReturnsErrorWithoutPanic reproduces P1 #2:
// Pre-canceled and mid-flight-canceled contexts must NEVER return nil (fake success) or panic
// on nil *xdsEntry across streaming, two-phase wave, and unaligned pinOrPopulateBlocks paths.
func TestXDSCanceledColdReadReturnsErrorWithoutPanic(t *testing.T) {
	const blockSize = 64 << 10
	store, tr := newTestXDSCachedStore(t, "none", blockSize, 1024<<10, 4)
	defer store.Close()

	payload := make([]byte, 4*blockSize)
	for i := range payload {
		payload[i] = byte(i*17 + 3)
	}
	writeTestSlice(t, store, 3001, payload)

	vram, devPtr := tr.allocVRAM(len(payload))
	devBuf, err := store.RegisterDeviceBuffer(devPtr, uint64(len(vram)))
	if err != nil {
		t.Fatalf("RegisterDeviceBuffer: %v", err)
	}
	defer store.UnregisterDeviceBuffer(devBuf)

	canceledCtx, cancelNow := context.WithCancel(context.Background())
	cancelNow()
	initBudget := store.xds.waveBudget

	// 1. Single cold block (streaming path): must return context.Canceled, not nil.
	for i := range vram {
		vram[i] = 0xDD
	}
	if err := store.ReadDeviceBatch(canceledCtx, []DeviceReadReq{{
		SliceID: 3001, SliceLen: len(payload), SliceOff: 0, Len: blockSize, Dst: devBuf, DstOff: 0,
	}}); !errors.Is(err, context.Canceled) {
		t.Fatalf("1-block canceled cold read: got err=%v, want context.Canceled", err)
	}

	// 2. Multi-block cold read (two-phase wave path): must return context.Canceled, not panic.
	if err := store.ReadDeviceBatch(canceledCtx, []DeviceReadReq{{
		SliceID: 3001, SliceLen: len(payload), SliceOff: 0, Len: 2 * blockSize, Dst: devBuf, DstOff: 0,
	}}); !errors.Is(err, context.Canceled) {
		t.Fatalf("2-block canceled cold read: got err=%v, want context.Canceled", err)
	}

	// 3. Multi-block cold unaligned read (pinOrPopulateBlocks): must return context.Canceled, not panic.
	if err := store.ReadDeviceBatch(canceledCtx, []DeviceReadReq{{
		SliceID: 3001, SliceLen: len(payload), SliceOff: 1337, Len: 2 * blockSize, Dst: devBuf, DstOff: 0,
	}}); !errors.Is(err, context.Canceled) {
		t.Fatalf("unaligned canceled cold read: got err=%v, want context.Canceled", err)
	}

	// 4. Mid-flight cancel during multi-block cold read: must return context.Canceled without panic or budget leak.
	tr.ioDelay = 15 * time.Millisecond
	midCtx, cancelMid := context.WithCancel(context.Background())
	go func() {
		time.Sleep(5 * time.Millisecond)
		cancelMid()
	}()
	if err := store.ReadDeviceBatch(midCtx, []DeviceReadReq{{
		SliceID: 3001, SliceLen: len(payload), SliceOff: 0, Len: 4 * blockSize, Dst: devBuf, DstOff: 0,
	}}); !errors.Is(err, context.Canceled) {
		t.Fatalf("mid-flight canceled cold read: got err=%v, want context.Canceled", err)
	}
	tr.ioDelay = 0

	if store.xds.waveBudget != initBudget {
		t.Fatalf("waveBudget leaked after cancellations: got %d want %d", store.xds.waveBudget, initBudget)
	}
	store.xds.mu.Lock()
	for k, e := range store.xds.entries {
		if e.pins != 0 {
			store.xds.mu.Unlock()
			t.Fatalf("entry %v still pinned (%d) after canceled reads", k, e.pins)
		}
	}
	store.xds.mu.Unlock()
}

// TestXDSExactSizeUnalignedBufferAndPaddedArena verifies P2 #4:
// 1. DeviceIOUnit exposes the hardware alignment unit (4096 B).
// 2. An exact-size 4000 B standalone buffer returns EINVAL when reading 4000 B (never overflows allocation).
// 3. A 4000 B read inside a 4096 B padded registered arena succeeds and preserves trailing sentinel bytes.
func TestXDSExactSizeUnalignedBufferAndPaddedArena(t *testing.T) {
	const blockSize = 64 << 10
	store, tr := newTestXDSCachedStore(t, "none", blockSize, 1024<<10, 2)
	defer store.Close()

	if unit := store.DeviceIOUnit(); unit != 4096 {
		t.Fatalf("DeviceIOUnit()=%d want 4096", unit)
	}
	payload := make([]byte, blockSize)
	for i := range payload {
		payload[i] = byte((i*19 + 5) & 0xff)
	}
	writeTestSlice(t, store, 3002, payload)

	// 1. Exact 4000 B standalone buffer -> rejected with EINVAL (envEnd 4096 > 4000).
	_, exactPtr := tr.allocVRAM(4000)
	exactBuf, err := store.RegisterDeviceBuffer(exactPtr, 4000)
	if err != nil {
		t.Fatalf("RegisterDeviceBuffer(4000): %v", err)
	}
	defer store.UnregisterDeviceBuffer(exactBuf)
	if err := store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
		SliceID: 3002, SliceLen: len(payload), SliceOff: 0, Len: 4000, Dst: exactBuf, DstOff: 0,
	}}); !errors.Is(err, syscall.EINVAL) {
		t.Fatalf("exact-size 4000B read: got %v, want EINVAL", err)
	}

	// 2. 4096 B padded arena reading exact 4000 B -> succeeds & preserves trailing 96 sentinel bytes.
	arena, arenaPtr := tr.allocVRAM(4096)
	for i := range arena {
		arena[i] = 0xC9
	}
	arenaBuf, err := store.RegisterDeviceBuffer(arenaPtr, 4096)
	if err != nil {
		t.Fatalf("RegisterDeviceBuffer(4096): %v", err)
	}
	defer store.UnregisterDeviceBuffer(arenaBuf)
	if err := store.ReadDeviceBatch(context.Background(), []DeviceReadReq{{
		SliceID: 3002, SliceLen: len(payload), SliceOff: 0, Len: 4000, Dst: arenaBuf, DstOff: 0,
	}}); err != nil {
		t.Fatalf("padded arena 4000B read failed: %v", err)
	}
	if !bytes.Equal(arena[:4000], payload[:4000]) {
		t.Fatal("padded arena 4000B payload mismatch")
	}
	for i := 4000; i < 4096; i++ {
		if arena[i] != 0xC9 {
			t.Fatalf("padded arena corrupted sentinel at %d: got 0x%02x want 0xC9", i, arena[i])
		}
	}
}

// TestXDSCacheCloseDoesNotHangWhenAllocCPUBufferStalls reproduces Go Bug #3-2:
// If a goroutine is blocked inside AllocCPUBuffer on a stalled control socket, xdsCache.close()
// must NOT deadlock in cpuWG.Wait() before invoking underlying client.Close().
func TestXDSCacheCloseDoesNotHangWhenAllocCPUBufferStalls(t *testing.T) {
	const blockSize = 64 << 10
	store, tr := newTestXDSCachedStore(t, "none", blockSize, 1024<<10, 2)
	xc := store.xds

	// Exhaust all 4 preallocated CPU buffers so the next acquireCPUBuf calls AllocCPUBuffer.
	held := make([]*xdsCPUBuf, 0, defaultXDSPrealloc)
	for i := range defaultXDSPrealloc {
		b, err := xc.acquireCPUBuf(context.Background())
		if err != nil {
			t.Fatalf("acquire prealloc %d: %v", i, err)
		}
		held = append(held, b)
	}

	blockCh := make(chan struct{})
	startedCh := make(chan struct{}, 1)
	defer close(blockCh)
	tr.mu.Lock()
	tr.allocBlockCh = blockCh
	tr.allocStarted = startedCh
	tr.mu.Unlock()

	allocDone := make(chan error, 1)
	go func() {
		b, err := xc.acquireCPUBuf(context.Background())
		if b != nil {
			b.release()
		}
		allocDone <- err
	}()
	<-startedCh

	// Release all actually-acquired CPU buffers; only the blocked AllocCPUBuffer RPC remains.
	for _, b := range held {
		b.release()
	}

	closeDone := make(chan error, 1)
	go func() {
		closeDone <- store.Close()
	}()

	select {
	case <-closeDone:
		if !tr.closeCalled.Load() {
			t.Fatal("store.Close() returned without calling underlying xds client Close()")
		}
	case <-time.After(300 * time.Millisecond):
		t.Fatal("store.Close() hung in cpuWG.Wait() while AllocCPUBuffer was stalled; client.Close() never called")
	}
}

func TestXDSBulkDMATimeoutDecoupledAndDeviceFaultExposed(t *testing.T) {
	const blockSize = 64 << 10
	// Default SDK GetTimeout is 5s; bulk xDS DMA timeout must remain >= defaultXDSIOUTimeout (30s).
	store, tr := newTestXDSCachedStore(t, "none", blockSize, 512<<10, 2)
	if store.xds.ioTimeout < defaultXDSIOUTimeout {
		t.Fatalf("expected xDS ioTimeout >= %v when GetTimeout=%v, got %v",
			defaultXDSIOUTimeout, store.conf.GetTimeout, store.xds.ioTimeout)
	}
	if err := store.DeviceFault(); err != nil {
		t.Fatalf("expected healthy store DeviceFault() == nil, got %v", err)
	}
	tr.mu.Lock()
	tr.faultErr = xdsclient.ErrTimeout
	tr.mu.Unlock()
	if !errors.Is(store.DeviceFault(), xdsclient.ErrTimeout) {
		t.Fatalf("expected DeviceFault() to wrap ErrTimeout, got %v", store.DeviceFault())
	}
}
