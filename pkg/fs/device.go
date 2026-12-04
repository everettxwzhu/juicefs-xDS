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
	"context"
	"errors"
	"io"
	"runtime/trace"
	"sync"
	"syscall"
	"time"

	"github.com/juicedata/juicefs/pkg/chunk"
	"github.com/juicedata/juicefs/pkg/meta"
	"github.com/juicedata/juicefs/pkg/vfs"
)

// DeviceFileReadReq describes a single file-to-device-memory read inside PreadDeviceBatch.
type DeviceFileReadReq struct {
	File    *File
	Buf     *chunk.DeviceBuffer
	DstOff  uint64
	Len     uint64
	FileOff int64
}

func toErrno(err error) syscall.Errno {
	if err == nil {
		return 0
	}
	var eno syscall.Errno
	if errors.As(err, &eno) {
		return eno
	}
	return syscall.EIO
}

func (fs *FileSystem) deviceReadMaxRetries() int {
	if fs.conf != nil && fs.conf.Meta.Retries > 0 {
		return fs.conf.Meta.Retries
	}
	return 3
}

func deviceReadRetryable(ctx context.Context, err error) (uint64, bool) {
	if err == nil || (ctx != nil && ctx.Err() != nil) {
		return 0, false
	}
	var srcErr *chunk.DeviceSourceReadError
	if errors.As(err, &srcErr) && srcErr.Retryable {
		return srcErr.SliceID, true
	}
	return 0, false
}

func waitDeviceRetry(ctx context.Context, trycnt int) error {
	var d time.Duration
	if trycnt < 30 {
		d = time.Duration((trycnt-1)*300+1) * time.Millisecond
	} else {
		d = 10 * time.Second
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

func chunkHasSlice(slices []meta.Slice, sliceID uint64) bool {
	if sliceID == 0 {
		return true
	}
	for i := range slices {
		if slices[i].Id == sliceID {
			return true
		}
	}
	return false
}

func (fs *FileSystem) deviceStore() chunk.DeviceStore {
	ds, _ := fs.store.(chunk.DeviceStore)
	return ds
}

// DeviceIOUnit returns the required xDS DMA alignment unit in bytes (e.g. 4096),
// or 0 if direct device DMA is not enabled on this FileSystem.
func (fs *FileSystem) DeviceIOUnit() uint64 {
	if ds := fs.deviceStore(); ds != nil {
		return ds.DeviceIOUnit()
	}
	return 0
}

// DeviceFault returns the fatal xDS session error if the underlying device store has
// entered a poisoned fault state (e.g. uncompleted DMA timeout), or nil if healthy.
func (fs *FileSystem) DeviceFault() error {
	if ds := fs.deviceStore(); ds != nil {
		return ds.DeviceFault()
	}
	return nil
}

// RegisterDeviceBuffer pins caller-owned accelerator memory via xDS for zero-copy P2P DMA reads.
// Hardware backend selection is negotiated transparently by xDS.
func (fs *FileSystem) RegisterDeviceBuffer(devPtr uintptr, size uint64) (*chunk.DeviceBuffer, syscall.Errno) {
	ds := fs.deviceStore()
	if ds == nil {
		return nil, syscall.ENOTSUP
	}
	buf, err := ds.RegisterDeviceBuffer(devPtr, size)
	if err != nil {
		return nil, toErrno(err)
	}
	return buf, 0
}

// UnregisterDeviceBuffer releases a previously registered accelerator memory region.
func (fs *FileSystem) UnregisterDeviceBuffer(buf *chunk.DeviceBuffer) syscall.Errno {
	ds := fs.deviceStore()
	if ds == nil {
		return syscall.ENOTSUP
	}
	return toErrno(ds.UnregisterDeviceBuffer(buf))
}

type batchChunkKey struct {
	inode Ino
	indx  uint32
}

type cachedChunkSlices struct {
	slices []meta.Slice
	ends   []uint32 // cumulative end offsets, lazily populated when len(slices) > 8 for O(log S) lookup
}

func makeCachedChunkSlices(slices []meta.Slice) cachedChunkSlices {
	cs := cachedChunkSlices{slices: slices}
	if len(slices) > 8 {
		ends := make([]uint32, len(slices))
		var pos uint32
		for i := range slices {
			pos += slices[i].Len
			ends[i] = pos
		}
		cs.ends = ends
	}
	return cs
}

var deviceSliceReqPool = sync.Pool{
	New: func() any {
		s := make([]chunk.DeviceReadReq, 0, 256)
		return &s
	},
}

func borrowDeviceSliceReqs(hint int) *[]chunk.DeviceReadReq {
	p := deviceSliceReqPool.Get().(*[]chunk.DeviceReadReq)
	if cap(*p) < hint {
		*p = make([]chunk.DeviceReadReq, 0, hint)
	} else {
		*p = (*p)[:0]
	}
	return p
}

func releaseDeviceSliceReqs(p *[]chunk.DeviceReadReq) {
	s := *p
	// Clear Dst pointers so pooled slices never retain DeviceBuffer objects for GC.
	clear(s)
	if cap(s) > 16384 {
		return
	}
	*p = s[:0]
	deviceSliceReqPool.Put(p)
}

// PreadDeviceBatch executes multiple cross-file / scattered device-memory reads in one
// batched submission to saturate xDS NVMe-to-VRAM queue depth.
func (fs *FileSystem) PreadDeviceBatch(ctx meta.Context, reqs []DeviceFileReadReq) (counts []int64, err syscall.Errno) {
	_, task := trace.NewTask(context.TODO(), "PreadDeviceBatch")
	defer task.End()
	l := vfs.NewLogContext(ctx)
	var totalBytes int64
	defer func() { fs.log(l, "PreadDeviceBatch (%d): (%d,%s)", len(reqs), totalBytes, errstr(err)) }()

	ds := fs.deviceStore()
	if ds == nil {
		return nil, syscall.ENOTSUP
	}
	counts = make([]int64, len(reqs))
	if len(reqs) == 0 {
		return counts, 0
	}

	// Phase 1: Validate all requests and snapshot/flush every distinct *File BEFORE
	// building the per-batch chunk slice cache so a later dirty writer's Flush cannot
	// be shadowed by slices cached by an earlier reader on the same inode.
	var (
		firstFile *File
		firstSize int64
		fileSizes map[*File]int64
	)
	for i := range reqs {
		r := &reqs[i]
		if r.File == nil || r.File.fs != fs || r.Buf == nil || r.FileOff < 0 {
			return nil, syscall.EINVAL
		}
		if firstFile == nil {
			fileSize, eno := r.File.snapshotForDeviceRead(ctx)
			if eno != 0 {
				return nil, eno
			}
			firstFile = r.File
			firstSize = fileSize
			continue
		}
		if r.File == firstFile {
			continue
		}
		if fileSizes == nil {
			fileSizes = make(map[*File]int64, min(len(reqs), 64))
			fileSizes[firstFile] = firstSize
		}
		if _, ok := fileSizes[r.File]; !ok {
			fileSize, eno := r.File.snapshotForDeviceRead(ctx)
			if eno != 0 {
				return nil, eno
			}
			fileSizes[r.File] = fileSize
		}
	}

	// Phase 2: Resolve chunk slices with per-batch deduplication after all flushes completed.
	// On retryable source-block read errors (e.g. stale slices after background compaction),
	// invalidate affected chunk metadata entries and retry with bounded backoff, matching vfs reader.
	sliceReqsPtr := borrowDeviceSliceReqs(len(reqs))
	defer releaseDeviceSliceReqs(sliceReqsPtr)

	maxRetries := fs.deviceReadMaxRetries()
	for attempt := 0; ; attempt++ {
		var (
			hasLastChunk bool
			lastCK       batchChunkKey
			lastCS       cachedChunkSlices
			chunkMap     map[batchChunkKey]cachedChunkSlices
		)
		resolveChunk := func(inode Ino, chunkIdx uint32) (cachedChunkSlices, syscall.Errno) {
			ck := batchChunkKey{inode: inode, indx: chunkIdx}
			if hasLastChunk && lastCK == ck {
				return lastCS, 0
			}
			if chunkMap != nil {
				if cs, ok := chunkMap[ck]; ok {
					lastCK, lastCS = ck, cs
					return cs, 0
				}
			}
			var sls []meta.Slice
			if eno := fs.m.Read(ctx, inode, chunkIdx, &sls); eno != 0 {
				return cachedChunkSlices{}, eno
			}
			cs := makeCachedChunkSlices(sls)
			if !hasLastChunk {
				hasLastChunk, lastCK, lastCS = true, ck, cs
				return cs, 0
			}
			if chunkMap == nil {
				chunkMap = make(map[batchChunkKey]cachedChunkSlices, min(len(reqs), 64))
				chunkMap[lastCK] = lastCS
			}
			chunkMap[ck] = cs
			lastCK, lastCS = ck, cs
			return cs, 0
		}

		sliceReqs := (*sliceReqsPtr)[:0]
		totalBytes = 0
		for i := range reqs {
			r := &reqs[i]
			fsize := firstSize
			if fileSizes != nil {
				fsize = fileSizes[r.File]
			}
			n, eno := r.File.appendDeviceSliceReqs(ctx, r.Buf, r.DstOff, r.Len, r.FileOff, fsize, resolveChunk, &sliceReqs)
			if eno != 0 {
				*sliceReqsPtr = sliceReqs
				return nil, eno
			}
			counts[i] = n
			totalBytes += n
		}
		*sliceReqsPtr = sliceReqs

		if len(sliceReqs) == 0 {
			return counts, 0
		}
		readErr := ds.ReadDeviceBatch(ctx, sliceReqs)
		if readErr == nil {
			fs.readSizeHistogram.Observe(float64(totalBytes))
			return counts, 0
		}
		failedSliceID, retryable := deviceReadRetryable(ctx, readErr)
		if !retryable {
			return nil, toErrno(readErr)
		}
		invalidated := false
		if chunkMap != nil {
			for ck, cs := range chunkMap {
				if chunkHasSlice(cs.slices, failedSliceID) {
					_ = fs.m.InvalidateChunkCache(meta.Background(), ck.inode, ck.indx)
					invalidated = true
				}
			}
			if !invalidated {
				for ck := range chunkMap {
					_ = fs.m.InvalidateChunkCache(meta.Background(), ck.inode, ck.indx)
				}
			}
		} else if hasLastChunk {
			_ = fs.m.InvalidateChunkCache(meta.Background(), lastCK.inode, lastCK.indx)
		}
		if attempt >= maxRetries {
			return nil, toErrno(readErr)
		}
		if waitErr := waitDeviceRetry(ctx, attempt+1); waitErr != nil {
			return nil, toErrno(waitErr)
		}
	}
}

func (f *File) invalidateRangeChunks(fileOff int64, length uint64) {
	if length == 0 {
		return
	}
	first := uint32(uint64(fileOff) >> meta.ChunkBits)
	last := uint32((uint64(fileOff) + length - 1) >> meta.ChunkBits)
	for idx := first; idx <= last; idx++ {
		_ = f.fs.m.InvalidateChunkCache(meta.Background(), f.inode, idx)
	}
}

func (f *File) execDeviceRead(ctx meta.Context, ds chunk.DeviceStore, buf *chunk.DeviceBuffer, dstOff, length uint64, fileOff, fileSize int64) (int64, syscall.Errno) {
	maxRetries := f.fs.deviceReadMaxRetries()
	var sliceReqs []chunk.DeviceReadReq
	for attempt := 0; ; attempt++ {
		sliceReqs = sliceReqs[:0]
		n, eno := f.appendDeviceSliceReqs(ctx, buf, dstOff, length, fileOff, fileSize, nil, &sliceReqs)
		if eno != 0 {
			return 0, eno
		}
		if len(sliceReqs) == 0 {
			return n, 0
		}
		readErr := ds.ReadDeviceBatch(ctx, sliceReqs)
		if readErr == nil {
			return n, 0
		}
		if _, retryable := deviceReadRetryable(ctx, readErr); !retryable {
			return 0, toErrno(readErr)
		}
		f.invalidateRangeChunks(fileOff, uint64(n))
		if attempt >= maxRetries {
			return 0, toErrno(readErr)
		}
		if waitErr := waitDeviceRetry(ctx, attempt+1); waitErr != nil {
			return 0, toErrno(waitErr)
		}
	}
}

// PreadDevice reads up to length bytes from fileOff directly into registered device memory.
// Safe for concurrent calls on the same *File; f.Mutex is only held briefly for dirty-write flush.
func (f *File) PreadDevice(ctx meta.Context, buf *chunk.DeviceBuffer, dstOff, length uint64, fileOff int64) (n int64, err error) {
	_, task := trace.NewTask(context.TODO(), "PreadDevice")
	defer task.End()
	l := vfs.NewLogContext(ctx)
	defer func() { f.fs.log(l, "PreadDevice (%s,%d,%d): (%d,%s)", f.path, length, fileOff, n, errstr(err)) }()

	ds := f.fs.deviceStore()
	if ds == nil {
		return 0, syscall.ENOTSUP
	}
	if buf == nil || fileOff < 0 {
		return 0, syscall.EINVAL
	}
	fileSize, eno := f.snapshotForDeviceRead(ctx)
	if eno != 0 {
		return 0, eno
	}
	if length == 0 {
		return 0, nil
	}
	if fileOff >= fileSize {
		return 0, io.EOF
	}

	n, eno = f.execDeviceRead(ctx, ds, buf, dstOff, length, fileOff, fileSize)
	if eno != 0 {
		return 0, eno
	}
	if n > 0 {
		f.fs.readSizeHistogram.Observe(float64(n))
	}
	return n, nil
}

// ReadDevice reads up to length bytes from the current file offset into registered device memory
// and advances the file offset by the number of bytes read.
func (f *File) ReadDevice(ctx meta.Context, buf *chunk.DeviceBuffer, dstOff, length uint64) (n int64, err error) {
	_, task := trace.NewTask(context.TODO(), "ReadDevice")
	defer task.End()
	l := vfs.NewLogContext(ctx)
	defer func() { f.fs.log(l, "ReadDevice (%s,%d): (%d,%s)", f.path, length, n, errstr(err)) }()

	ds := f.fs.deviceStore()
	if ds == nil {
		return 0, syscall.ENOTSUP
	}
	if buf == nil {
		return 0, syscall.EINVAL
	}

	f.Lock()
	defer f.Unlock()

	fileSize, eno := f.snapshotForDeviceReadLocked(ctx)
	if eno != 0 {
		return 0, eno
	}
	if length == 0 {
		return 0, nil
	}
	if f.offset >= fileSize {
		return 0, io.EOF
	}

	n, eno = f.execDeviceRead(ctx, ds, buf, dstOff, length, f.offset, fileSize)
	if eno != 0 {
		return 0, eno
	}
	if n > 0 {
		f.offset += n
		f.fs.readSizeHistogram.Observe(float64(n))
	}
	return n, nil
}

func (f *File) snapshotForDeviceRead(ctx meta.Context) (int64, syscall.Errno) {
	f.Lock()
	defer f.Unlock()
	return f.snapshotForDeviceReadLocked(ctx)
}

func (f *File) snapshotForDeviceReadLocked(ctx meta.Context) (int64, syscall.Errno) {
	if f.info.IsDir() {
		return 0, syscall.EISDIR
	}
	if f.flags&vfs.MODE_MASK_R == 0 {
		return 0, syscall.EBADF
	}
	if f.data != nil {
		return 0, syscall.ENOTSUP
	}
	if f.wdata != nil {
		if eno := f.wdata.Flush(ctx); eno != 0 {
			return 0, eno
		}
	}
	return f.info.Size(), 0
}

func (f *File) appendDeviceSliceReqs(ctx meta.Context, buf *chunk.DeviceBuffer, dstOff, length uint64, fileOff, fileSize int64, resolveChunk func(Ino, uint32) (cachedChunkSlices, syscall.Errno), out *[]chunk.DeviceReadReq) (int64, syscall.Errno) {
	if length == 0 || fileOff >= fileSize {
		return 0, 0
	}
	want := length
	if avail := uint64(fileSize - fileOff); want > avail {
		want = avail
	}

	off := uint64(fileOff)
	rem := want
	curDst := dstOff
	for rem > 0 {
		chunkIdx := uint32(off >> meta.ChunkBits)
		chunkOff := uint32(off % meta.ChunkSize)
		chunkTake := min(uint64(meta.ChunkSize-chunkOff), rem)

		var cs cachedChunkSlices
		if resolveChunk != nil {
			var eno syscall.Errno
			cs, eno = resolveChunk(f.inode, chunkIdx)
			if eno != 0 {
				return 0, eno
			}
		} else {
			var slices []meta.Slice
			if eno := f.fs.m.Read(ctx, f.inode, chunkIdx, &slices); eno != 0 {
				return 0, eno
			}
			cs.slices = slices
		}

		slices := cs.slices
		var (
			pos      uint32
			startIdx int
			read     uint64
		)
		curOff := chunkOff
		// Use O(log S) binary search on fragmented chunks (>8 slices) via cached prefix end-offsets.
		if len(cs.ends) > 0 {
			lo, hi := 0, len(cs.ends)
			for lo < hi {
				mid := int(uint(lo+hi) >> 1)
				if cs.ends[mid] <= curOff {
					lo = mid + 1
				} else {
					hi = mid
				}
			}
			startIdx = lo
			if startIdx > 0 {
				pos = cs.ends[startIdx-1]
			}
		}
		for i := startIdx; i < len(slices); i++ {
			s := &slices[i]
			if curOff < pos+s.Len {
				take := min(uint64(pos+s.Len-curOff), chunkTake-read)
				if s.Id == 0 {
					*out = append(*out, chunk.DeviceReadReq{
						SliceID: 0,
						Len:     int(take),
						Dst:     buf,
						DstOff:  curDst,
					})
				} else {
					*out = append(*out, chunk.DeviceReadReq{
						SliceID:  s.Id,
						SliceLen: int(s.Size),
						SliceOff: int(s.Off + (curOff - pos)),
						Len:      int(take),
						Dst:      buf,
						DstOff:   curDst,
					})
				}
				read += take
				curOff += uint32(take)
				curDst += take
				if read >= chunkTake {
					break
				}
			}
			pos += s.Len
		}
		if read < chunkTake {
			// Unwritten trailing portion within the chunk before EOF is zero-filled.
			tail := chunkTake - read
			*out = append(*out, chunk.DeviceReadReq{
				SliceID: 0,
				Len:     int(tail),
				Dst:     buf,
				DstOff:  curDst,
			})
			curDst += tail
		}
		off += chunkTake
		rem -= chunkTake
	}
	return int64(want), 0
}
