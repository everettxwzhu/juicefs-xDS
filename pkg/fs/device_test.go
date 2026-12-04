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

package fs

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"math/rand"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/juicedata/juicefs/pkg/chunk"
	"github.com/juicedata/juicefs/pkg/meta"
	"github.com/juicedata/juicefs/pkg/object"
	"github.com/juicedata/juicefs/pkg/vfs"
)

// fakeDeviceChunkStore wraps a real ChunkStore and implements chunk.DeviceStore in memory
// so pkg/fs device APIs (chunk/slice resolution, holes, dirty flush, batching) are tested end-to-end.
type fakeDeviceChunkStore struct {
	chunk.ChunkStore
	mu          sync.Mutex
	nextDevAddr uintptr
	nextRef     uint64
	allocs      map[uintptr][]byte
	registered  map[uint64][]byte
	batchCalls  atomic.Int64
	closed      atomic.Bool
	injectErr   error
	faultErr    error
}

func newFakeDeviceChunkStore(base chunk.ChunkStore) *fakeDeviceChunkStore {
	return &fakeDeviceChunkStore{
		ChunkStore:  base,
		nextDevAddr: 0x7e0000000000,
		nextRef:     1,
		allocs:      make(map[uintptr][]byte),
		registered:  make(map[uint64][]byte),
	}
}

func (s *fakeDeviceChunkStore) allocVRAM(size int) ([]byte, uintptr) {
	s.mu.Lock()
	defer s.mu.Unlock()
	b := make([]byte, size)
	addr := s.nextDevAddr
	s.nextDevAddr += uintptr(size) + 4096
	s.allocs[addr] = b
	return b, addr
}

func (s *fakeDeviceChunkStore) DeviceIOUnit() uint64 {
	return 4096
}

func (s *fakeDeviceChunkStore) DeviceFault() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.faultErr
}

func (s *fakeDeviceChunkStore) RegisterDeviceBuffer(devPtr uintptr, size uint64) (*chunk.DeviceBuffer, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	b, ok := s.allocs[devPtr]
	if !ok || uint64(len(b)) < size {
		return nil, syscall.EINVAL
	}
	ref := s.nextRef
	s.nextRef++
	s.registered[ref] = b[:size]
	return &chunk.DeviceBuffer{Ref: ref, Ptr: devPtr, Size: size}, nil
}

func (s *fakeDeviceChunkStore) UnregisterDeviceBuffer(buf *chunk.DeviceBuffer) error {
	if buf == nil || buf.Ref == 0 {
		return syscall.EINVAL
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.registered[buf.Ref]; !ok {
		return syscall.ENOENT
	}
	delete(s.registered, buf.Ref)
	buf.Ref = 0
	return nil
}

func (s *fakeDeviceChunkStore) ReadDeviceBatch(ctx context.Context, reqs []chunk.DeviceReadReq) error {
	s.batchCalls.Add(1)
	s.mu.Lock()
	inj := s.injectErr
	s.mu.Unlock()
	if inj != nil {
		return inj
	}
	for _, r := range reqs {
		if r.Len <= 0 {
			continue
		}
		if r.Dst == nil || r.Dst.Ref == 0 {
			return syscall.EINVAL
		}
		s.mu.Lock()
		dst, ok := s.registered[r.Dst.Ref]
		s.mu.Unlock()
		if !ok || r.DstOff+uint64(r.Len) > uint64(len(dst)) {
			return syscall.EINVAL
		}
		target := dst[r.DstOff : r.DstOff+uint64(r.Len)]
		if r.SliceID == 0 {
			clear(target)
			continue
		}
		reader := s.NewReader(r.SliceID, r.SliceLen)
		p := chunk.NewOffPage(r.Len)
		got := 0
		for got < r.Len {
			sub := p.Slice(got, r.Len-got)
			n, err := reader.ReadAt(ctx, sub, r.SliceOff+got)
			sub.Release()
			if n == 0 && err != nil {
				p.Release()
				return &chunk.DeviceSourceReadError{SliceID: r.SliceID, Err: err, Retryable: true}
			}
			got += n
		}
		copy(target, p.Data[:r.Len])
		p.Release()
	}
	return nil
}

func (s *fakeDeviceChunkStore) Close() error {
	s.closed.Store(true)
	return nil
}

func createTestDeviceFS(t *testing.T) (*FileSystem, *fakeDeviceChunkStore) {
	t.Helper()
	m := meta.NewClient("memkv://", nil)
	format := &meta.Format{
		Name:      "devtest",
		BlockSize: 64, // 64 KiB blocks for fast multi-block tests
		Capacity:  1 << 30,
	}
	if err := m.Init(format, true); err != nil {
		t.Fatalf("meta init: %v", err)
	}
	conf := vfs.Config{
		Meta: meta.DefaultConf(),
		Chunk: &chunk.Config{
			BlockSize:   format.BlockSize << 10,
			MaxUpload:   4,
			MaxDownload: 16,
			BufferSize:  64 << 20,
		},
		DirEntryTimeout: time.Millisecond * 100,
		EntryTimeout:    time.Millisecond * 100,
		AttrTimeout:     time.Millisecond * 100,
	}
	conf.Chunk.SelfCheck("fs-dev-test")
	objStore, err := object.CreateStorage("mem", "", "", "", "")
	if err != nil {
		t.Fatalf("object storage: %v", err)
	}
	base := chunk.NewCachedStore(objStore, *conf.Chunk, nil)
	devStore := newFakeDeviceChunkStore(base)
	jfs, err := NewFileSystem(&conf, m, devStore, nil)
	if err != nil {
		t.Fatalf("NewFileSystem: %v", err)
	}
	return jfs, devStore
}

func TestDeviceReadMultiChunkSparseDirtyFlushAndBatch(t *testing.T) {
	jfs, devStore := createTestDeviceFS(t)
	ctx := meta.NewContext(1, 0, []uint32{0})

	// 1. Multi-chunk file (> 64 MiB ChunkSize) with sparse hole in the middle and unaligned tail.
	// Create() returns a readable+writable handle so SDK modes like Python "w+b"/"x+b" can pread_device.
	f1, eno := jfs.Create(ctx, "/multi.bin", 0666, 022)
	if eno != 0 {
		t.Fatalf("create /multi.bin: %s", eno)
	}
	vram, ptr := devStore.allocVRAM(256 << 10)
	buf, eno := jfs.RegisterDeviceBuffer(ptr, uint64(len(vram)))
	if eno != 0 {
		t.Fatalf("RegisterDeviceBuffer: %s", eno)
	}
	partA := make([]byte, 128<<10)
	partB := make([]byte, (96<<10)+123)
	rng := rand.New(rand.NewSource(11))
	rng.Read(partA)
	rng.Read(partB)

	if _, eno := f1.Pwrite(ctx, partA, 0); eno != 0 {
		t.Fatalf("pwrite partA: %s", eno)
	}
	// Write across chunk boundary (ChunkSize - 32 KiB) leaving a large sparse hole in chunk 0.
	crossOff := int64(meta.ChunkSize - (32 << 10))
	if _, eno := f1.Pwrite(ctx, partB, crossOff); eno != 0 {
		t.Fatalf("pwrite partB: %s", eno)
	}

	// Verify dirty-write flush on PreadDevice BEFORE closing f1!

	// Read window spanning [crossOff - 16 KiB, crossOff + len(partB) + 4096) -> clamps at EOF!
	readStart := crossOff - (16 << 10)
	wantLen := int64((16 << 10) + len(partB))
	n, err := f1.PreadDevice(ctx, buf, 0, uint64(wantLen+4096), readStart)
	if err != nil || n != wantLen {
		t.Fatalf("PreadDevice dirty/cross-chunk: n=%d want=%d err=%v", n, wantLen, err)
	}
	if !bytes.Equal(vram[:16<<10], make([]byte, 16<<10)) {
		t.Fatal("sparse hole prefix before crossOff not zero-filled")
	}
	if !bytes.Equal(vram[16<<10:wantLen], partB) {
		t.Fatal("cross-chunk partB data mismatch")
	}

	// EOF past end of file returns io.EOF.
	if n, err := f1.PreadDevice(ctx, buf, 0, 4096, crossOff+int64(len(partB))); err != io.EOF || n != 0 {
		t.Fatalf("expected io.EOF at end of file, got n=%d err=%v", n, err)
	}

	// Sequential ReadDevice advances file offset.
	if _, err := f1.Seek(ctx, 0, io.SeekStart); err != nil {
		t.Fatalf("Seek: %v", err)
	}
	clear(vram)
	if n, err := f1.ReadDevice(ctx, buf, 0, 64<<10); err != nil || n != 64<<10 {
		t.Fatalf("ReadDevice 1: n=%d err=%v", n, err)
	}
	if n, err := f1.ReadDevice(ctx, buf, 64<<10, 64<<10); err != nil || n != 64<<10 {
		t.Fatalf("ReadDevice 2: n=%d err=%v", n, err)
	}
	if !bytes.Equal(vram[:128<<10], partA) {
		t.Fatal("sequential ReadDevice data mismatch")
	}
	if eno := f1.Close(ctx); eno != 0 {
		t.Fatalf("close f1: %s", eno)
	}

	// 2. Second file + cross-file PreadDeviceBatch in a single store batch call.
	f2, eno := jfs.Create(ctx, "/second.bin", 0666, 022)
	if eno != 0 {
		t.Fatalf("create /second.bin: %s", eno)
	}
	data2 := make([]byte, 80<<10)
	rng.Read(data2)
	if _, eno := f2.Write(ctx, data2); eno != 0 {
		t.Fatalf("write f2: %s", eno)
	}
	if eno := f2.Close(ctx); eno != 0 {
		t.Fatalf("close f2: %s", eno)
	}

	r1, eno := jfs.Open(ctx, "/multi.bin", vfs.MODE_MASK_R)
	if eno != 0 {
		t.Fatalf("open f1: %s", eno)
	}
	defer r1.Close(ctx)
	r2, eno := jfs.Open(ctx, "/second.bin", vfs.MODE_MASK_R)
	if eno != 0 {
		t.Fatalf("open f2: %s", eno)
	}
	defer r2.Close(ctx)

	clear(vram)
	before := devStore.batchCalls.Load()
	counts, eno := jfs.PreadDeviceBatch(ctx, []DeviceFileReadReq{
		{File: r1, Buf: buf, DstOff: 0, Len: 32 << 10, FileOff: 4096},
		{File: r2, Buf: buf, DstOff: 32 << 10, Len: uint64(len(data2)), FileOff: 0},
		{File: r1, Buf: buf, DstOff: 128 << 10, Len: 8192, FileOff: crossOff},
	})
	if eno != 0 {
		t.Fatalf("PreadDeviceBatch: %s", eno)
	}
	if devStore.batchCalls.Load() != before+1 {
		t.Fatalf("expected 1 combined ReadDeviceBatch call, got %d", devStore.batchCalls.Load()-before)
	}
	if counts[0] != 32<<10 || counts[1] != int64(len(data2)) || counts[2] != 8192 {
		t.Fatalf("unexpected batch counts: %v", counts)
	}
	if !bytes.Equal(vram[:32<<10], partA[4096:4096+(32<<10)]) ||
		!bytes.Equal(vram[32<<10:(32<<10)+len(data2)], data2) ||
		!bytes.Equal(vram[128<<10:(128<<10)+8192], partB[:8192]) {
		t.Fatal("PreadDeviceBatch data mismatch")
	}

	// 3. Concurrent PreadDevice on a single shared *File handle.
	const threads = 8
	var wg sync.WaitGroup
	errCh := make(chan error, threads)
	for id := range threads {
		wg.Go(func() {
			tvram, tptr := devStore.allocVRAM(16 << 10)
			tbuf, eno := jfs.RegisterDeviceBuffer(tptr, uint64(len(tvram)))
			if eno != 0 {
				errCh <- eno
				return
			}
			defer jfs.UnregisterDeviceBuffer(tbuf)
			off := int64(id * (16 << 10))
			n, err := r1.PreadDevice(ctx, tbuf, 0, 16<<10, off)
			if err != nil || n != 16<<10 {
				errCh <- err
				return
			}
			if !bytes.Equal(tvram, partA[off:off+(16<<10)]) {
				errCh <- syscall.EIO
			}
		})
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent PreadDevice failed: %v", err)
	}

	if eno := jfs.UnregisterDeviceBuffer(buf); eno != 0 {
		t.Fatalf("UnregisterDeviceBuffer: %s", eno)
	}

	// 4. Write-only file handle must be rejected with EBADF on single & batch device reads.
	wo, eno := jfs.Open(ctx, "/second.bin", vfs.MODE_MASK_W)
	if eno != 0 {
		t.Fatalf("open write-only: %s", eno)
	}
	defer wo.Close(ctx)
	buf2, eno := jfs.RegisterDeviceBuffer(ptr, uint64(len(vram)))
	if eno != 0 {
		t.Fatalf("RegisterDeviceBuffer 2: %s", eno)
	}
	defer jfs.UnregisterDeviceBuffer(buf2)
	if _, err := wo.PreadDevice(ctx, buf2, 0, 4096, 0); err != syscall.EBADF {
		t.Fatalf("expected EBADF for write-only PreadDevice, got %v", err)
	}
	if _, err := wo.ReadDevice(ctx, buf2, 0, 4096); err != syscall.EBADF {
		t.Fatalf("expected EBADF for write-only ReadDevice, got %v", err)
	}
	if _, eno := jfs.PreadDeviceBatch(ctx, []DeviceFileReadReq{
		{File: wo, Buf: buf2, DstOff: 0, Len: 4096, FileOff: 0},
	}); eno != syscall.EBADF {
		t.Fatalf("expected EBADF for write-only PreadDeviceBatch, got %s", eno)
	}

	// 5. P1-4 regression: [reader, dirty_writer] on the same inode in one PreadDeviceBatch
	// must flush dirty_writer BEFORE caching per-batch slices so dirty_writer reads its own 0xBB write.
	fInit, eno := jfs.Create(ctx, "/same_inode_dirty.bin", 0666, 022)
	if eno != 0 {
		t.Fatalf("create /same_inode_dirty.bin: %s", eno)
	}
	if _, eno := fInit.Write(ctx, bytes.Repeat([]byte{0xAA}, 4096)); eno != 0 {
		t.Fatalf("write 0xAA: %s", eno)
	}
	if eno := fInit.Close(ctx); eno != 0 {
		t.Fatalf("close init: %s", eno)
	}

	rdSame, eno := jfs.Open(ctx, "/same_inode_dirty.bin", vfs.MODE_MASK_R)
	if eno != 0 {
		t.Fatalf("open reader: %s", eno)
	}
	defer rdSame.Close(ctx)
	wrSame, eno := jfs.Open(ctx, "/same_inode_dirty.bin", vfs.MODE_MASK_R|vfs.MODE_MASK_W)
	if eno != 0 {
		t.Fatalf("open rw writer: %s", eno)
	}
	defer wrSame.Close(ctx)
	if _, eno := wrSame.Pwrite(ctx, bytes.Repeat([]byte{0xBB}, 4096), 0); eno != 0 {
		t.Fatalf("dirty overwrite 0xBB: %s", eno)
	}

	clear(vram[:8192])
	bCounts, eno := jfs.PreadDeviceBatch(ctx, []DeviceFileReadReq{
		{File: rdSame, Buf: buf2, DstOff: 0, Len: 4096, FileOff: 0},
		{File: wrSame, Buf: buf2, DstOff: 4096, Len: 4096, FileOff: 0},
	})
	if eno != 0 || bCounts[0] != 4096 || bCounts[1] != 4096 {
		t.Fatalf("same-inode dirty batch failed: counts=%v eno=%s", bCounts, eno)
	}
	if !bytes.Equal(vram[4096:8192], bytes.Repeat([]byte{0xBB}, 4096)) {
		t.Fatalf("P1-4 stale slice read: writer saw 0x%02x instead of flushed 0xBB", vram[4096])
	}

	if err := jfs.Close(); err != nil {
		t.Fatalf("jfs.Close: %v", err)
	}
	if !devStore.closed.Load() {
		t.Fatal("expected FileSystem.Close to close DeviceStore")
	}
}

func TestDeviceBatchFragmentedBinarySearchAndMultiFile(t *testing.T) {
	jfs, devStore := createTestDeviceFS(t)
	defer jfs.Close()
	jfs.conf.Meta.OpenCache = 0 // verify cold meta path with OpenCache disabled
	ctx := meta.NewContext(1, 0, []uint32{0})

	// 1. Create a fragmented file with 32 flushed 8 KiB slices (>8 threshold for O(log S) lookup).
	const (
		numSlices = 32
		sliceSize = 8 << 10
		totalSize = numSlices * sliceSize
	)
	expected := make([]byte, totalSize)
	for i := range expected {
		expected[i] = byte((i*13 + i/4096) ^ 0x6B)
	}
	ff, eno := jfs.Create(ctx, "/frag.bin", 0666, 022)
	if eno != 0 {
		t.Fatalf("create /frag.bin: %s", eno)
	}
	for i := range numSlices {
		if _, eno := ff.Write(ctx, expected[i*sliceSize:(i+1)*sliceSize]); eno != 0 {
			t.Fatalf("write slice %d: %s", i, eno)
		}
		if eno := ff.Flush(ctx); eno != 0 {
			t.Fatalf("flush slice %d: %s", i, eno)
		}
	}
	// Extend with 16 KiB trailing sparse hole to test binary-search beyond ends[last].
	if eno := ff.Truncate(ctx, uint64(totalSize+(16<<10))); eno != 0 {
		t.Fatalf("truncate: %s", eno)
	}
	if eno := ff.Close(ctx); eno != 0 {
		t.Fatalf("close /frag.bin: %s", eno)
	}

	rf, eno := jfs.Open(ctx, "/frag.bin", vfs.MODE_MASK_R)
	if eno != 0 {
		t.Fatalf("open /frag.bin: %s", eno)
	}
	defer rf.Close(ctx)

	vram, vramPtr := devStore.allocVRAM(512 << 10)
	for i := range vram {
		vram[i] = 0xCC
	}
	buf, eno := jfs.RegisterDeviceBuffer(vramPtr, uint64(len(vram)))
	if eno != 0 {
		t.Fatalf("RegisterDeviceBuffer: %s", eno)
	}
	defer jfs.UnregisterDeviceBuffer(buf)

	var reqs []DeviceFileReadReq
	var dstPos uint64
	// Test start, cross-slice boundaries, end of written slices, and trailing sparse hole.
	offsets := []struct {
		off int64
		len uint64
	}{
		{0, 4096},
		{sliceSize - 4096, 8192},    // spans slice 0 -> 1
		{15*sliceSize + 4096, 8192}, // spans slice 15 -> 16
		{31*sliceSize + 4096, 4096}, // last written 4K
		{totalSize, 8192},           // pure trailing sparse hole
		{totalSize - 4096, 12288},   // spans last written 4K + 8K hole
	}
	for _, tc := range offsets {
		reqs = append(reqs, DeviceFileReadReq{
			File: rf, Buf: buf, DstOff: dstPos, Len: tc.len, FileOff: tc.off,
		})
		dstPos += tc.len
	}
	counts, eno := jfs.PreadDeviceBatch(ctx, reqs)
	if eno != 0 {
		t.Fatalf("fragmented PreadDeviceBatch: %s", eno)
	}
	dstPos = 0
	for i, tc := range offsets {
		if uint64(counts[i]) != tc.len {
			t.Fatalf("req %d count=%d want=%d", i, counts[i], tc.len)
		}
		got := vram[dstPos : dstPos+tc.len]
		want := make([]byte, tc.len)
		if tc.off < totalSize {
			copyLen := min(int(tc.len), totalSize-int(tc.off))
			copy(want[:copyLen], expected[tc.off:int(tc.off)+copyLen])
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("req %d (off=%d len=%d) data mismatch", i, tc.off, tc.len)
		}
		dstPos += tc.len
	}

	// 2. 20 distinct files with OpenCache=0 exercises multi-file cold meta resolution.
	const nFiles = 20
	files := make([]*File, nFiles)
	multiReqs := make([]DeviceFileReadReq, nFiles)
	for i := range nFiles {
		p := fmt.Sprintf("/cold_%02d.bin", i)
		wf, eno := jfs.Create(ctx, p, 0666, 022)
		if eno != 0 {
			t.Fatalf("create %s: %s", p, eno)
		}
		if _, eno := wf.Write(ctx, bytes.Repeat([]byte{byte(i + 1)}, 4096)); eno != 0 {
			t.Fatalf("write %s: %s", p, eno)
		}
		_ = wf.Close(ctx)
		f, eno := jfs.Open(ctx, p, vfs.MODE_MASK_R)
		if eno != 0 {
			t.Fatalf("open %s: %s", p, eno)
		}
		defer f.Close(ctx)
		files[i] = f
		multiReqs[i] = DeviceFileReadReq{File: f, Buf: buf, DstOff: uint64(i) * 4096, Len: 4096, FileOff: 0}
	}
	clear(vram[:nFiles*4096])
	mCounts, eno := jfs.PreadDeviceBatch(ctx, multiReqs)
	if eno != 0 {
		t.Fatalf("parallel cold meta PreadDeviceBatch: %s", eno)
	}
	for i := range nFiles {
		if mCounts[i] != 4096 || !bytes.Equal(vram[i*4096:(i+1)*4096], bytes.Repeat([]byte{byte(i + 1)}, 4096)) {
			t.Fatalf("parallel cold meta file %d mismatch", i)
		}
	}
}

type staleSliceMeta struct {
	meta.Meta
	mu          sync.Mutex
	targetIno   Ino
	staleSlice  meta.Slice
	invalidated atomic.Int64
	staleActive bool
}

func (m *staleSliceMeta) Read(ctx meta.Context, inode Ino, indx uint32, slices *[]meta.Slice) syscall.Errno {
	m.mu.Lock()
	active := m.staleActive && inode == m.targetIno && indx == 0
	stale := m.staleSlice
	m.mu.Unlock()
	if active {
		*slices = []meta.Slice{stale}
		return 0
	}
	return m.Meta.Read(ctx, inode, indx, slices)
}

func (m *staleSliceMeta) InvalidateChunkCache(ctx meta.Context, inode Ino, indx uint32) syscall.Errno {
	m.invalidated.Add(1)
	m.mu.Lock()
	if inode == m.targetIno && indx == 0 {
		m.staleActive = false
	}
	m.mu.Unlock()
	return m.Meta.InvalidateChunkCache(ctx, inode, indx)
}

// TestDeviceReadStaleSliceInvalidatesAndRetries verifies P2 #4:
//  1. PreadDevice and PreadDeviceBatch invalidate chunk metadata cache and retry on stale slices
//     (matching standard vfs reader recovery after compaction deletes old slice objects).
//  2. Non-retryable DMA errors (e.g. DMA timeout) must NEVER invalidate chunk cache or retry.
func TestDeviceReadStaleSliceInvalidatesAndRetries(t *testing.T) {
	baseMeta := meta.NewClient("memkv://", nil)
	format := &meta.Format{
		Name:      "staletest",
		BlockSize: 64,
		Capacity:  1 << 30,
	}
	if err := baseMeta.Init(format, true); err != nil {
		t.Fatalf("meta init: %v", err)
	}
	sm := &staleSliceMeta{Meta: baseMeta}
	conf := vfs.Config{
		Meta: meta.DefaultConf(),
		Chunk: &chunk.Config{
			BlockSize:   format.BlockSize << 10,
			MaxUpload:   4,
			MaxDownload: 16,
			BufferSize:  64 << 20,
		},
		DirEntryTimeout: 100 * time.Millisecond,
		EntryTimeout:    100 * time.Millisecond,
		AttrTimeout:     100 * time.Millisecond,
	}
	conf.Chunk.SelfCheck("fs-stale-test")
	objStore, err := object.CreateStorage("mem", "", "", "", "")
	if err != nil {
		t.Fatalf("object storage: %v", err)
	}
	devStore := newFakeDeviceChunkStore(chunk.NewCachedStore(objStore, *conf.Chunk, nil))
	jfs, err := NewFileSystem(&conf, sm, devStore, nil)
	if err != nil {
		t.Fatalf("NewFileSystem: %v", err)
	}

	ctx := meta.NewContext(1, 0, []uint32{0})
	payload := bytes.Repeat([]byte{0x6B}, 4096)
	wf, eno := jfs.Create(ctx, "/compacted.bin", 0666, 022)
	if eno != 0 {
		t.Fatalf("create: %s", eno)
	}
	if _, eno := wf.Write(ctx, payload); eno != 0 {
		t.Fatalf("write: %s", eno)
	}
	_ = wf.Close(ctx)

	rf, eno := jfs.Open(ctx, "/compacted.bin", vfs.MODE_MASK_R)
	if eno != 0 {
		t.Fatalf("open: %s", eno)
	}
	defer rf.Close(ctx)

	vram, ptr := devStore.allocVRAM(8192)
	buf, eno := jfs.RegisterDeviceBuffer(ptr, uint64(len(vram)))
	if eno != 0 {
		t.Fatalf("RegisterDeviceBuffer: %s", eno)
	}
	defer jfs.UnregisterDeviceBuffer(buf)

	// 1. PreadDevice recovers after stale slice triggers InvalidateChunkCache + retry.
	sm.mu.Lock()
	sm.targetIno = rf.inode
	sm.staleSlice = meta.Slice{Id: 999999, Size: 4096, Off: 0, Len: 4096}
	sm.staleActive = true
	sm.mu.Unlock()
	sm.invalidated.Store(0)
	clear(vram)

	n, err := rf.PreadDevice(ctx, buf, 0, 4096, 0)
	if err != nil || n != 4096 {
		t.Fatalf("PreadDevice stale slice recovery failed: n=%d err=%v", n, err)
	}
	if !bytes.Equal(vram[:4096], payload) {
		t.Fatal("PreadDevice recovered payload mismatch")
	}
	if sm.invalidated.Load() != 1 {
		t.Fatalf("expected 1 chunk cache invalidation on PreadDevice, got %d", sm.invalidated.Load())
	}

	// 2. PreadDeviceBatch also recovers cleanly after stale slice triggers InvalidateChunkCache + retry.
	sm.mu.Lock()
	sm.staleActive = true
	sm.mu.Unlock()
	sm.invalidated.Store(0)
	clear(vram)

	counts, eno := jfs.PreadDeviceBatch(ctx, []DeviceFileReadReq{{
		File: rf, Buf: buf, DstOff: 0, Len: 4096, FileOff: 0,
	}})
	if eno != 0 || len(counts) != 1 || counts[0] != 4096 {
		t.Fatalf("PreadDeviceBatch stale slice recovery failed: counts=%v eno=%s", counts, eno)
	}
	if !bytes.Equal(vram[:4096], payload) {
		t.Fatal("PreadDeviceBatch recovered payload mismatch")
	}
	if sm.invalidated.Load() != 1 {
		t.Fatalf("expected 1 chunk cache invalidation on PreadDeviceBatch, got %d", sm.invalidated.Load())
	}

	// 3. Non-retryable DMA error (e.g. ETIMEDOUT) must NOT invalidate chunk cache or retry.
	sm.invalidated.Store(0)
	beforeCalls := devStore.batchCalls.Load()
	devStore.mu.Lock()
	devStore.injectErr = syscall.ETIMEDOUT
	devStore.mu.Unlock()
	if _, err := rf.PreadDevice(ctx, buf, 0, 4096, 0); err != syscall.ETIMEDOUT {
		t.Fatalf("expected ETIMEDOUT for DMA failure, got %v", err)
	}
	if sm.invalidated.Load() != 0 {
		t.Fatalf("non-retryable DMA error must not invalidate chunk cache, got %d", sm.invalidated.Load())
	}
	if got := devStore.batchCalls.Load() - beforeCalls; got != 1 {
		t.Fatalf("non-retryable DMA error must not retry, got %d attempts", got)
	}

	// 4. DeviceFault reports underlying poisoned xDS session state.
	if err := jfs.DeviceFault(); err != nil {
		t.Fatalf("expected nil DeviceFault on healthy store, got %v", err)
	}
	devStore.mu.Lock()
	devStore.faultErr = syscall.ETIMEDOUT
	devStore.mu.Unlock()
	if err := jfs.DeviceFault(); err != syscall.ETIMEDOUT {
		t.Fatalf("expected ETIMEDOUT from DeviceFault, got %v", err)
	}
}
