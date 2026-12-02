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

func (fs *FileSystem) deviceStore() chunk.DeviceStore {
	ds, _ := fs.store.(chunk.DeviceStore)
	return ds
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

type batchChunkCache struct {
	hasLast bool
	lastKey batchChunkKey
	lastVal cachedChunkSlices
	m       map[batchChunkKey]cachedChunkSlices
}

func (c *batchChunkCache) get(k batchChunkKey) (cachedChunkSlices, bool) {
	if c.hasLast && c.lastKey == k {
		return c.lastVal, true
	}
	if c.m != nil {
		if v, ok := c.m[k]; ok {
			c.lastKey = k
			c.lastVal = v
			c.hasLast = true
			return v, true
		}
	}
	return cachedChunkSlices{}, false
}

func (c *batchChunkCache) put(k batchChunkKey, v cachedChunkSlices, hint int) {
	if !c.hasLast {
		c.lastKey = k
		c.lastVal = v
		c.hasLast = true
		return
	}
	if c.lastKey == k {
		c.lastVal = v
		return
	}
	if c.m == nil {
		c.m = make(map[batchChunkKey]cachedChunkSlices, min(hint, 64))
		c.m[c.lastKey] = c.lastVal
	}
	c.m[k] = v
	c.lastKey = k
	c.lastVal = v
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
		// Don't retain gigantic one-off allocations forever in sync.Pool.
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
	// Fast single-file path avoids allocating a map for single-file batches (e.g. 4096x4K).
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
	var chunkCache batchChunkCache

	// When metadata open cache is disabled and a batch touches many distinct files/chunks,
	// resolve distinct chunk slice tables concurrently to hide metadata round-trip latency.
	if fs.conf != nil && fs.conf.Meta.OpenCache == 0 && len(fileSizes) >= 16 {
		seen := make(map[batchChunkKey]struct{}, min(len(reqs), 256))
		keys := make([]batchChunkKey, 0, min(len(reqs), 256))
		for i := range reqs {
			r := &reqs[i]
			fsize := firstSize
			if fileSizes != nil {
				fsize = fileSizes[r.File]
			}
			if r.Len == 0 || r.FileOff >= fsize {
				continue
			}
			want := r.Len
			if avail := uint64(fsize - r.FileOff); want > avail {
				want = avail
			}
			startChunk := uint32(uint64(r.FileOff) >> meta.ChunkBits)
			endChunk := uint32((uint64(r.FileOff) + want - 1) >> meta.ChunkBits)
			for ci := startChunk; ci <= endChunk; ci++ {
				ck := batchChunkKey{inode: r.File.inode, indx: ci}
				if _, ok := seen[ck]; !ok {
					seen[ck] = struct{}{}
					keys = append(keys, ck)
				}
			}
		}
		if len(keys) >= 16 {
			type readRes struct {
				cs  cachedChunkSlices
				eno syscall.Errno
			}
			res := make([]readRes, len(keys))
			workers := min(8, len(keys))
			jobs := make(chan int, len(keys))
			for idx := range keys {
				jobs <- idx
			}
			close(jobs)
			var wg sync.WaitGroup
			for w := 0; w < workers; w++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					for idx := range jobs {
						ck := keys[idx]
						var sls []meta.Slice
						eno := fs.m.Read(ctx, ck.inode, ck.indx, &sls)
						if eno != 0 {
							res[idx].eno = eno
							continue
						}
						res[idx].cs = makeCachedChunkSlices(sls)
					}
				}()
			}
			wg.Wait()
			chunkCache.m = make(map[batchChunkKey]cachedChunkSlices, len(keys))
			for idx, r := range res {
				if r.eno != 0 {
					return nil, r.eno
				}
				chunkCache.m[keys[idx]] = r.cs
			}
		}
	}

	sliceReqsPtr := borrowDeviceSliceReqs(len(reqs))
	defer releaseDeviceSliceReqs(sliceReqsPtr)
	sliceReqs := *sliceReqsPtr

	for i := range reqs {
		r := &reqs[i]
		fsize := firstSize
		if fileSizes != nil {
			fsize = fileSizes[r.File]
		}
		n, eno := r.File.appendDeviceSliceReqs(ctx, r.Buf, r.DstOff, r.Len, r.FileOff, fsize, &chunkCache, len(reqs), &sliceReqs)
		if eno != 0 {
			*sliceReqsPtr = sliceReqs
			return nil, eno
		}
		counts[i] = n
		totalBytes += n
	}
	*sliceReqsPtr = sliceReqs

	if len(sliceReqs) > 0 {
		if readErr := ds.ReadDeviceBatch(ctx, sliceReqs); readErr != nil {
			return nil, toErrno(readErr)
		}
		fs.readSizeHistogram.Observe(float64(totalBytes))
	}
	return counts, 0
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

	var sliceReqs []chunk.DeviceReadReq
	n, eno = f.appendDeviceSliceReqs(ctx, buf, dstOff, length, fileOff, fileSize, nil, 0, &sliceReqs)
	if eno != 0 {
		return 0, eno
	}
	if len(sliceReqs) > 0 {
		if readErr := ds.ReadDeviceBatch(ctx, sliceReqs); readErr != nil {
			return 0, toErrno(readErr)
		}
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

	var sliceReqs []chunk.DeviceReadReq
	n, eno = f.appendDeviceSliceReqs(ctx, buf, dstOff, length, f.offset, fileSize, nil, 0, &sliceReqs)
	if eno != 0 {
		return 0, eno
	}
	if len(sliceReqs) > 0 {
		if readErr := ds.ReadDeviceBatch(ctx, sliceReqs); readErr != nil {
			return 0, toErrno(readErr)
		}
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

func (f *File) appendDeviceSliceReqs(ctx meta.Context, buf *chunk.DeviceBuffer, dstOff, length uint64, fileOff, fileSize int64, chunkCache *batchChunkCache, batchHint int, out *[]chunk.DeviceReadReq) (int64, syscall.Errno) {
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
		chunkTake := uint64(meta.ChunkSize - chunkOff)
		if chunkTake > rem {
			chunkTake = rem
		}

		var cs cachedChunkSlices
		if chunkCache != nil {
			ck := batchChunkKey{inode: f.inode, indx: chunkIdx}
			if cached, ok := chunkCache.get(ck); ok {
				cs = cached
			} else {
				var slices []meta.Slice
				if eno := f.fs.m.Read(ctx, f.inode, chunkIdx, &slices); eno != 0 {
					return 0, eno
				}
				cs = makeCachedChunkSlices(slices)
				chunkCache.put(ck, cs, batchHint)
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
				take := uint64(pos + s.Len - curOff)
				if take > chunkTake-read {
					take = chunkTake - read
				}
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
