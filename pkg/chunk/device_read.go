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

	"github.com/juicedata/juicefs/pkg/object"
	"github.com/juicedata/juicefs/pkg/utils"
	"github.com/juicedata/juicefs/pkg/xdsclient"
)

func (store *cachedStore) xdsCache() *xdsCache {
	return store.xds
}

func (store *cachedStore) DeviceIOUnit() uint64 {
	if xc := store.xdsCache(); xc != nil {
		return xc.ioUnit
	}
	return 0
}

func (store *cachedStore) RegisterDeviceBuffer(devPtr uintptr, size uint64) (*DeviceBuffer, error) {
	xc := store.xdsCache()
	if xc == nil {
		return nil, syscall.ENOTSUP
	}
	return xc.registerDeviceBuffer(devPtr, size)
}

func (store *cachedStore) UnregisterDeviceBuffer(buf *DeviceBuffer) error {
	xc := store.xdsCache()
	if xc == nil {
		return syscall.ENOTSUP
	}
	return xc.unregisterDeviceBuffer(buf)
}

func (store *cachedStore) Close() error {
	if xc := store.xdsCache(); xc != nil {
		return xc.close()
	}
	return nil
}

type alignedBlockTask struct {
	sliceID  uint64
	sliceLen int
	blockLen int
	key      xdsBlockKey
	blockOff uint64 // ioUnit-aligned offset inside block
	length   uint64 // ioUnit-aligned transfer length
	dstPtr   uint64 // DeviceBuffer base virtual address for physical-range coordination
	dstRef   uint64
	dstOff   uint64 // ioUnit-aligned offset inside DeviceBuffer
}

type unalignedSeg struct {
	req   DeviceReadReq
	isRMW bool // true for sub-ioUnit head/tail sector; false for ioUnit-aligned destination with unaligned slice offset
}

var alignedTaskPool = sync.Pool{
	New: func() any {
		s := make([]alignedBlockTask, 0, 256)
		return &s
	},
}

func borrowAlignedTasks(hint int) *[]alignedBlockTask {
	p := alignedTaskPool.Get().(*[]alignedBlockTask)
	if cap(*p) < hint {
		*p = make([]alignedBlockTask, 0, hint)
	} else {
		*p = (*p)[:0]
	}
	return p
}

func releaseAlignedTasks(p *[]alignedBlockTask) {
	if p == nil {
		return
	}
	s := *p
	if cap(s) > 16384 {
		return
	}
	*p = s[:0]
	alignedTaskPool.Put(p)
}

// ReadDeviceBatch transfers all requested slice ranges directly into registered device memory via xDS.
// Aligned ranges execute on the zero-copy NVMe -> PCIe P2P DMA -> VRAM fast path; cache misses
// stream from ObjectStorage into pooled xDS hugepage buffers -> NVMe cache -> P2P DMA concurrently.
// Unaligned offsets/tails are handled transparently via xDS staging/RMW with zero vendor GPU code.
func (store *cachedStore) ReadDeviceBatch(ctx context.Context, reqs []DeviceReadReq) error {
	xc := store.xdsCache()
	if xc == nil {
		return syscall.ENOTSUP
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(reqs) == 0 {
		return nil
	}

	ioUnit := xc.ioUnit
	alignedPtr := borrowAlignedTasks(len(reqs))
	defer releaseAlignedTasks(alignedPtr)
	alignedTasks := *alignedPtr
	var unaligned []unalignedSeg

	for _, req := range reqs {
		if req.Len <= 0 {
			continue
		}
		if req.Dst == nil || req.Dst.Ref == 0 || req.Dst.owner != xc || req.SliceOff < 0 {
			return syscall.EINVAL
		}
		if req.SliceID != 0 && req.SliceOff+req.Len > req.SliceLen {
			return syscall.EINVAL
		}
		if req.DstOff > req.Dst.Size || uint64(req.Len) > req.Dst.Size-req.DstOff {
			return syscall.EINVAL
		}
		envEnd := alignUpU64(req.DstOff+uint64(req.Len), ioUnit)
		if envEnd > req.Dst.Size {
			return syscall.EINVAL
		}

		// Fast path: destination offset, length, and source slice offset are all ioUnit-aligned.
		if req.DstOff%ioUnit == 0 && uint64(req.Len)%ioUnit == 0 &&
			(req.SliceID == 0 || uint64(req.SliceOff)%ioUnit == 0) {
			store.appendAlignedTasks(req, ioUnit, &alignedTasks, &unaligned)
			continue
		}

		// General unaligned split: [optional head sector] + [aligned middle] + [optional tail sector].
		curDstOff := req.DstOff
		curSliceOff := req.SliceOff
		rem := uint64(req.Len)

		if mis := curDstOff % ioUnit; mis != 0 {
			head := ioUnit - mis
			if head > rem {
				head = rem
			}
			unaligned = append(unaligned, unalignedSeg{
				req: DeviceReadReq{
					SliceID:  req.SliceID,
					SliceLen: req.SliceLen,
					SliceOff: curSliceOff,
					Len:      int(head),
					Dst:      req.Dst,
					DstOff:   curDstOff,
				},
				isRMW: true,
			})
			curDstOff += head
			curSliceOff += int(head)
			rem -= head
		}

		if midLen := alignDownU64(rem, ioUnit); midLen > 0 {
			midReq := DeviceReadReq{
				SliceID:  req.SliceID,
				SliceLen: req.SliceLen,
				SliceOff: curSliceOff,
				Len:      int(midLen),
				Dst:      req.Dst,
				DstOff:   curDstOff,
			}
			if req.SliceID == 0 || uint64(curSliceOff)%ioUnit == 0 {
				store.appendAlignedTasks(midReq, ioUnit, &alignedTasks, &unaligned)
			} else {
				unaligned = append(unaligned, unalignedSeg{req: midReq, isRMW: false})
			}
			curDstOff += midLen
			curSliceOff += int(midLen)
			rem -= midLen
		}

		if rem > 0 {
			unaligned = append(unaligned, unalignedSeg{
				req: DeviceReadReq{
					SliceID:  req.SliceID,
					SliceLen: req.SliceLen,
					SliceOff: curSliceOff,
					Len:      int(rem),
					Dst:      req.Dst,
					DstOff:   curDstOff,
				},
				isRMW: true,
			})
		}
	}

	*alignedPtr = alignedTasks
	if len(alignedTasks) > 0 {
		if err := store.execAlignedTasks(ctx, xc, alignedTasks); err != nil {
			return guardDeviceReadErr(ctx, xc, err)
		}
	}
	if len(unaligned) > 0 {
		if err := store.execUnalignedSegs(ctx, xc, unaligned); err != nil {
			return guardDeviceReadErr(ctx, xc, err)
		}
	}
	return nil
}

func guardDeviceReadErr(ctx context.Context, xc *xdsCache, err error) error {
	if err == nil {
		return nil
	}
	var srcErr *DeviceSourceReadError
	if errors.As(err, &srcErr) && srcErr.Retryable && (ctx.Err() != nil || xc.client.HasUncompletedDMA()) {
		return &DeviceSourceReadError{SliceID: srcErr.SliceID, Err: srcErr.Err, Retryable: false}
	}
	return err
}

func (store *cachedStore) appendAlignedTasks(req DeviceReadReq, ioUnit uint64, out *[]alignedBlockTask, unaligned *[]unalignedSeg) {
	dstPtr := uint64(req.Dst.Ptr)
	if req.SliceID == 0 {
		rem := uint64(req.Len)
		dstOff := req.DstOff
		for rem > 0 {
			take := rem
			if take > uint64(store.conf.BlockSize) {
				take = uint64(store.conf.BlockSize)
			}
			*out = append(*out, alignedBlockTask{
				sliceID: 0,
				length:  take,
				dstPtr:  dstPtr,
				dstRef:  req.Dst.Ref,
				dstOff:  dstOff,
			})
			dstOff += take
			rem -= take
		}
		return
	}

	s := sliceForRead(req.SliceID, req.SliceLen, store)
	off := req.SliceOff
	rem := req.Len
	dstOff := req.DstOff
	for rem > 0 {
		indx := s.index(off)
		boff := off % store.conf.BlockSize
		bsize := s.blockSize(indx)
		take := min(rem, bsize-boff)
		if uint64(boff)%ioUnit != 0 || uint64(take)%ioUnit != 0 {
			*unaligned = append(*unaligned, unalignedSeg{
				req: DeviceReadReq{
					SliceID:  req.SliceID,
					SliceLen: req.SliceLen,
					SliceOff: off,
					Len:      take,
					Dst:      req.Dst,
					DstOff:   dstOff,
				},
				isRMW: uint64(take)%ioUnit != 0 || dstOff%ioUnit != 0,
			})
		} else {
			*out = append(*out, alignedBlockTask{
				sliceID:  req.SliceID,
				sliceLen: req.SliceLen,
				blockLen: bsize,
				key:      xdsBlockKey{sliceID: req.SliceID, indx: uint32(indx)},
				blockOff: uint64(boff),
				length:   uint64(take),
				dstPtr:   dstPtr,
				dstRef:   req.Dst.Ref,
				dstOff:   dstOff,
			})
		}
		off += take
		dstOff += uint64(take)
		rem -= take
	}
}

func (store *cachedStore) execAlignedTasks(ctx context.Context, xc *xdsCache, tasks []alignedBlockTask) error {
	start := time.Now()
	pinnedPtr, hitOpsPtr, hitMask, misses, hitCnt, hitByte := xc.pinBatch(tasks)
	var (
		pinned []*xdsEntry
		hitOps []xdsclient.IOOp
	)
	if pinnedPtr != nil {
		pinned = *pinnedPtr
	}
	if hitOpsPtr != nil {
		hitOps = *hitOpsPtr
	}
	defer func() {
		leaked := xc.client.HasUncompletedDMA()
		if len(pinned) > 0 && !leaked {
			xc.unpinAll(pinned)
		}
		if !leaked {
			releaseXDSPinned(pinnedPtr)
			releaseXDSIOOps(hitOpsPtr)
		}
	}()

	if hitCnt > 0 {
		store.cacheHits.Add(float64(hitCnt))
		store.cacheHitBytes.Add(float64(hitByte))
	}

	// Fast path: 100% cache hit -> single batched submission with zero extra goroutines,
	// zero string allocations, and only 2 mutex acquisitions total (pinBatch + unpinAll).
	if len(misses) == 0 {
		hitMask.rlock()
		err := xc.client.ExecOps(hitOps, store.conf.GetTimeout)
		hitMask.runlock()
		if err != nil {
			return err
		}
		if hitCnt > 0 {
			store.cacheReadHist.Observe(time.Since(start).Seconds())
		}
		return nil
	}

	// Execute already-pinned hits BEFORE miss writes so NVMe reads and 4 MiB cache writes
	// do not contend on the same SSD, and release hit pins immediately so misses can reuse slots.
	if len(hitOps) > 0 {
		hitPinned := pinned
		pinned = nil
		hitMask.rlock()
		ioErr := xc.client.ExecOps(hitOps, store.conf.GetTimeout)
		hitMask.runlock()
		if !xc.client.HasUncompletedDMA() {
			xc.unpinAll(hitPinned)
		}
		if ioErr != nil {
			return ioErr
		}
	}

	// Group misses by unique block key so each missing block is fetched and populated once.
	groupIdx := make(map[xdsBlockKey]int, len(misses))
	groups := make([]alignedMissGroup, 0, len(misses))
	var missByte int64
	for _, t := range misses {
		missByte += int64(t.length)
		if idx, ok := groupIdx[t.key]; ok {
			groups[idx].tasks = append(groups[idx].tasks, t)
		} else {
			groupIdx[t.key] = len(groups)
			s := sliceForRead(t.sliceID, t.sliceLen, store)
			groups = append(groups, alignedMissGroup{
				key:      t.key,
				objKey:   s.key(int(t.key.indx)),
				blockLen: t.blockLen,
				tasks:    []alignedBlockTask{t},
			})
		}
	}
	store.cacheMiss.Add(float64(len(misses)))
	store.cacheMissBytes.Add(float64(missByte))

	maxW := min(store.conf.MaxDownload, xc.cpuPoolCap)
	if maxW < 1 {
		maxW = 1
	}

	// Process misses in two-phase waves (Phase 1: parallel NVMe writes -> Phase 2: single batched
	// NVMe->VRAM P2P read) to avoid NVMe read/write channel contention. Wave width is bounded by
	// a non-blocking global waveBudget (<= totalDataSlots/2), falling back to W=1 single-slot
	// streaming whenever budget is exhausted so multi-caller deadlock is mathematically impossible.
	const maxWaveBlocks = 64
	for pos := 0; pos < len(groups); {
		if err := ctx.Err(); err != nil {
			return err
		}
		rem := len(groups) - pos
		waveGrant := xc.tryAcquireWaveBudget(min(rem, maxWaveBlocks))
		if waveGrant >= 2 {
			wave := groups[pos : pos+waveGrant]
			pos += waveGrant
			err := store.execMissGroups(ctx, xc, wave, maxW, true)
			xc.releaseWaveBudget(waveGrant)
			if err != nil {
				return err
			}
			continue
		}

		// High-pressure / tiny-cache fallback: single-slot streaming (each worker pins at most 1 slot).
		if err := store.execMissGroups(ctx, xc, groups[pos:], maxW, false); err != nil {
			return err
		}
		break
	}

	if hitCnt > 0 {
		store.cacheReadHist.Observe(time.Since(start).Seconds())
	}
	return nil
}

type alignedMissGroup struct {
	key      xdsBlockKey
	objKey   string
	blockLen int
	tasks    []alignedBlockTask
}

func (store *cachedStore) execMissGroups(ctx context.Context, xc *xdsCache, groups []alignedMissGroup, maxW int, twoPhase bool) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	var (
		entries             []*xdsEntry
		wg                  sync.WaitGroup
		errMu               sync.Mutex
		firstErr            error
		completed           atomic.Int64
		workCtx, cancelWork = context.WithCancel(ctx)
	)
	if twoPhase {
		entries = make([]*xdsEntry, len(groups))
	}
	defer cancelWork()
	recordErr := func(err error) {
		if err == nil {
			return
		}
		errMu.Lock()
		if firstErr == nil {
			firstErr = err
		}
		errMu.Unlock()
		cancelWork()
	}

	workers := min(len(groups), maxW)
	jobs := make(chan int, len(groups))
	for i := range groups {
		jobs <- i
	}
	close(jobs)

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for idx := range jobs {
				if err := workCtx.Err(); err != nil {
					recordErr(err)
					return
				}
				g := groups[idx]
				e, err := store.populateXDSBlock(workCtx, xc, g.key, g.objKey, g.blockLen)
				if err != nil {
					recordErr(err)
					return
				}
				if twoPhase {
					entries[idx] = e
					completed.Add(1)
					continue
				}
				var ops []xdsclient.IOOp
				var dstMask dstStripeMask
				for _, t := range g.tasks {
					dstMask.addRange(t.dstPtr+t.dstOff, t.length, xc.ioUnit)
					ops = appendCoalescedReadOp(ops, xc.slotSize, e.blobHandle, e.blobOff+t.blockOff, t.length, t.dstRef, t.dstOff)
				}
				dstMask.rlock()
				ioErr := xc.client.ExecOps(ops, store.conf.GetTimeout)
				dstMask.runlock()
				if !xc.client.HasUncompletedDMA() {
					xc.unpin(e)
				}
				if ioErr != nil {
					recordErr(ioErr)
					return
				}
				completed.Add(1)
			}
		}()
	}
	wg.Wait()

	if firstErr == nil && completed.Load() != int64(len(groups)) {
		if err := ctx.Err(); err != nil {
			firstErr = err
		} else {
			firstErr = context.Canceled
		}
	}
	if !twoPhase {
		return firstErr
	}
	if firstErr == nil {
		if err := ctx.Err(); err != nil {
			firstErr = err
		}
	}
	if firstErr == nil {
		for _, e := range entries {
			if e == nil {
				firstErr = context.Canceled
				break
			}
		}
	}
	if firstErr != nil {
		if !xc.client.HasUncompletedDMA() {
			xc.unpinAll(entries)
		}
		return firstErr
	}

	// Phase 2: Pure NVMe->VRAM P2P read wave (single batched ExecOps across the entire wave).
	readOps := make([]xdsclient.IOOp, 0, len(groups))
	var dstMask dstStripeMask
	for i, g := range groups {
		e := entries[i]
		for _, t := range g.tasks {
			dstMask.addRange(t.dstPtr+t.dstOff, t.length, xc.ioUnit)
			readOps = appendCoalescedReadOp(readOps, xc.slotSize, e.blobHandle, e.blobOff+t.blockOff, t.length, t.dstRef, t.dstOff)
		}
	}
	dstMask.rlock()
	ioErr := xc.client.ExecOps(readOps, store.conf.GetTimeout)
	dstMask.runlock()
	if !xc.client.HasUncompletedDMA() {
		xc.unpinAll(entries)
	}
	return ioErr
}

// appendCoalescedReadOp merges adjacent source ranges within the same slot/cluster into either
// a single larger OpRead (contiguous destination) or an OpReadV (scattered destination).
// Never crosses a slotSize boundary so every op stays within one SPDK cluster (blob_fast_map).
func appendCoalescedReadOp(ops []xdsclient.IOOp, slotSize uint64, blobHandle uintptr, blobOff, length, dstRef, dstOff uint64) []xdsclient.IOOp {
	if n := len(ops); n > 0 {
		last := &ops[n-1]
		lastSlot := last.BlobOffset / slotSize
		curSlot := blobOff / slotSize
		if last.BlobHandle == blobHandle && lastSlot == curSlot && last.BlobOffset+last.Size == blobOff {
			if last.Kind == xdsclient.OpRead && last.BufferRef == dstRef && last.BufferOffset+last.Size == dstOff {
				last.Size += length
				return ops
			}
			// Convert to OpReadV or extend existing OpReadV within same slot.
			if last.Kind == xdsclient.OpRead {
				last.Kind = xdsclient.OpReadV
				last.Slices = []xdsclient.BufferSlice{
					{BufferRef: last.BufferRef, Offset: last.BufferOffset, Length: last.Size},
					{BufferRef: dstRef, Offset: dstOff, Length: length},
				}
				last.BufferRef = 0
				last.BufferOffset = 0
				last.Size += length
				return ops
			}
			if last.Kind == xdsclient.OpReadV {
				prev := &last.Slices[len(last.Slices)-1]
				if prev.BufferRef == dstRef && prev.Offset+prev.Length == dstOff {
					prev.Length += length
				} else {
					last.Slices = append(last.Slices, xdsclient.BufferSlice{
						BufferRef: dstRef,
						Offset:    dstOff,
						Length:    length,
					})
				}
				last.Size += length
				return ops
			}
		}
	}
	return append(ops, xdsclient.IOOp{
		Kind:         xdsclient.OpRead,
		BlobHandle:   blobHandle,
		BlobOffset:   blobOff,
		BufferRef:    dstRef,
		BufferOffset: dstOff,
		Size:         length,
	})
}

type errLocalBCacheRead struct{ err error }

func (e errLocalBCacheRead) Error() string { return e.err.Error() }
func (e errLocalBCacheRead) Unwrap() error { return e.err }

// populateXDSBlock loads a missing block into xdsCache and returns the pinned entry.
// In bypass mode, it opportunistically reuses JuiceFS's local bcache if the block is already
// cached there (avoiding redundant ObjectStorage fetches on hybrid CPU->GPU reads); otherwise it
// streams from ObjectStorage directly into an xDS hugepage buffer without polluting bcache.
// Acquires currentDownload BEFORE populateAndPin (global rank 1 -> 2 -> 4).
func (store *cachedStore) populateXDSBlock(ctx context.Context, xc *xdsCache, key xdsBlockKey, objKey string, blockLen int) (*xdsEntry, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if e := xc.pin(key); e != nil {
		return e, nil
	}
	if store.conf.CacheEnabled() {
		if r, err := store.bcache.load(objKey); err == nil {
			e, popErr := xc.populateAndPin(ctx, key, blockLen, func(_ context.Context, cbuf *xdsCPUBuf) error {
				n, rerr := r.ReadAt(cbuf.buf.Data[:blockLen], 0)
				if !store.conf.OSCache {
					dropOSCache(r)
				}
				if rerr == io.EOF && n == blockLen {
					return nil
				}
				if rerr != nil {
					return errLocalBCacheRead{rerr}
				}
				if n < blockLen {
					return errLocalBCacheRead{io.ErrUnexpectedEOF}
				}
				return nil
			})
			_ = r.Close()
			if popErr == nil {
				return e, nil
			}
			var localErr errLocalBCacheRead
			if !errors.As(popErr, &localErr) {
				return nil, popErr
			}
			logger.Warnf("xds bypass local bcache load %s failed (%v), falling back to object storage", objKey, localErr.err)
			store.bcache.remove(objKey, false)
		}
	}
	select {
	case store.currentDownload <- struct{}{}:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	defer func() { <-store.currentDownload }()

	return xc.populateAndPin(ctx, key, blockLen, func(fillCtx context.Context, cbuf *xdsCPUBuf) error {
		return store.downloadBlockInto(fillCtx, key.sliceID, objKey, cbuf, blockLen)
	})
}

func (store *cachedStore) downloadBlockInto(ctx context.Context, sliceID uint64, key string, cbuf *xdsCPUBuf, blockLen int) error {
	dst := cbuf.buf.Data[:blockLen]
	needed := store.compressor.CompressBound(blockLen)
	compressed := needed > blockLen
	if store.downLimit != nil && !compressed {
		store.downLimit.Wait(int64(blockLen))
	}

	var (
		rawBuf []byte
		tmpPg  *Page
		start  = time.Now()
	)
	if compressed {
		tmpPg = NewOffPage(needed)
		defer tmpPg.Release()
		rawBuf = tmpPg.Data
		// Hold an extra Page reference for the background WithTimeout goroutine so a timeout
		// never returns tmpPg to the pool while io.ReadFull is still writing into rawBuf.
		tmpPg.Acquire()
	} else {
		rawBuf = dst
		// Hold an extra CPU buffer lease for the background WithTimeout goroutine so a timeout
		// never returns cbuf to cpuPool or unmaps it in Close() while io.ReadFull is still running.
		cbuf.acquire()
	}

	tmp := getResult{sc: object.DefaultStorageClass}
	err := utils.WithTimeout(ctx, func(cCtx context.Context) error {
		if compressed {
			defer tmpPg.Release()
		} else {
			defer cbuf.release()
		}
		in, getErr := store.storage.Get(cCtx, key, 0, -1, object.WithRequestID(&tmp.reqID), object.WithStorageClass(&tmp.sc))
		if getErr == nil {
			tmp.n, getErr = io.ReadFull(in, rawBuf)
			_ = in.Close()
		}
		if compressed && errors.Is(getErr, io.ErrUnexpectedEOF) {
			getErr = nil
		}
		return getErr
	}, store.conf.GetTimeout)
	if errors.Is(err, context.Canceled) {
		return err
	}

	used := time.Since(start)
	res := getResult{sc: object.DefaultStorageClass}
	if err == nil {
		res = tmp
	}
	logRequest("GET", key, "", res.reqID, err, used)
	if store.downLimit != nil && compressed {
		store.downLimit.Wait(int64(res.n))
	}
	store.objectDataBytes.WithLabelValues("GET", res.sc).Add(float64(res.n))
	store.objectReqsHistogram.WithLabelValues("GET", res.sc).Observe(used.Seconds())
	if err != nil {
		store.objectReqErrors.Add(1)
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return &DeviceSourceReadError{
			SliceID:   sliceID,
			Err:       fmt.Errorf("get %s: %w", key, err),
			Retryable: true,
		}
	}
	if compressed {
		sem := cbuf.cache.decompSem
		if sem != nil {
			sem <- struct{}{}
			res.n, err = store.compressor.Decompress(dst, rawBuf[:res.n])
			<-sem
		} else {
			res.n, err = store.compressor.Decompress(dst, rawBuf[:res.n])
		}
	}
	if err != nil || res.n < blockLen {
		return &DeviceSourceReadError{
			SliceID:   sliceID,
			Err:       fmt.Errorf("read %s fully: %v (%d < %d) after %s", key, err, res.n, blockLen, used),
			Retryable: ctx.Err() == nil,
		}
	}
	return nil
}

var _ DeviceStore = (*cachedStore)(nil)
