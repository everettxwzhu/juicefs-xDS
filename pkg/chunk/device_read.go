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
	"slices"
	"sync"
	"syscall"
	"time"

	"github.com/juicedata/juicefs/pkg/object"
	"github.com/juicedata/juicefs/pkg/utils"
	"github.com/juicedata/juicefs/pkg/xdsclient"
)

func (store *cachedStore) xdsCache() *xdsCache {
	return store.xds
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
			return err
		}
	}
	if len(unaligned) > 0 {
		if err := store.execUnalignedSegs(ctx, xc, unaligned); err != nil {
			return err
		}
	}
	return nil
}

func (store *cachedStore) appendAlignedTasks(req DeviceReadReq, ioUnit uint64, out *[]alignedBlockTask, unaligned *[]unalignedSeg) {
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
	pinnedPtr, hitOpsPtr, misses, hitCnt, hitByte := xc.pinBatch(tasks)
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
		if err := xc.client.ExecOps(hitOps, store.conf.GetTimeout); err != nil {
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
		ioErr := xc.client.ExecOps(hitOps, store.conf.GetTimeout)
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
		rem := len(groups) - pos
		waveGrant := xc.tryAcquireWaveBudget(min(rem, maxWaveBlocks))
		if waveGrant >= 2 {
			wave := groups[pos : pos+waveGrant]
			pos += waveGrant
			err := store.execMissWaveTwoPhase(ctx, xc, wave, maxW)
			xc.releaseWaveBudget(waveGrant)
			if err != nil {
				return err
			}
			continue
		}

		// High-pressure / tiny-cache fallback: single-slot streaming (each worker pins at most 1 slot).
		if err := store.execMissGroupsStreaming(ctx, xc, groups[pos:], maxW); err != nil {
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

func (store *cachedStore) execMissWaveTwoPhase(ctx context.Context, xc *xdsCache, wave []alignedMissGroup, maxW int) error {
	entries := make([]*xdsEntry, len(wave))
	var (
		wg                  sync.WaitGroup
		errMu               sync.Mutex
		firstErr            error
		workCtx, cancelWork = context.WithCancel(ctx)
	)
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

	// Phase 1: Pure NVMe write wave (concurrent storage/bcache fetch + OpWrite, zero OpRead).
	workers := min(len(wave), maxW)
	jobs := make(chan int, len(wave))
	for i := range wave {
		jobs <- i
	}
	close(jobs)

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for idx := range jobs {
				if workCtx.Err() != nil {
					return
				}
				g := wave[idx]
				e, err := store.populateXDSBlock(workCtx, xc, g.key, g.objKey, g.blockLen)
				if err != nil {
					recordErr(err)
					return
				}
				entries[idx] = e
			}
		}()
	}
	wg.Wait()

	if firstErr != nil {
		if !xc.client.HasUncompletedDMA() {
			xc.unpinAll(entries)
		}
		return firstErr
	}

	// Phase 2: Pure NVMe->VRAM P2P read wave (single batched ExecOps across the entire wave).
	readOps := make([]xdsclient.IOOp, 0, len(wave))
	for i, g := range wave {
		e := entries[i]
		for _, t := range g.tasks {
			readOps = appendCoalescedReadOp(readOps, xc.slotSize, e.blobHandle, e.blobOff+t.blockOff, t.length, t.dstRef, t.dstOff)
		}
	}
	ioErr := xc.client.ExecOps(readOps, store.conf.GetTimeout)
	if !xc.client.HasUncompletedDMA() {
		xc.unpinAll(entries)
	}
	return ioErr
}

func (store *cachedStore) execMissGroupsStreaming(ctx context.Context, xc *xdsCache, groups []alignedMissGroup, maxW int) error {
	var (
		wg                  sync.WaitGroup
		errMu               sync.Mutex
		firstErr            error
		workCtx, cancelWork = context.WithCancel(ctx)
	)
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
	jobs := make(chan alignedMissGroup, len(groups))
	for _, g := range groups {
		jobs <- g
	}
	close(jobs)

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for g := range jobs {
				if workCtx.Err() != nil {
					return
				}
				e, err := store.populateXDSBlock(workCtx, xc, g.key, g.objKey, g.blockLen)
				if err != nil {
					recordErr(err)
					return
				}
				var ops []xdsclient.IOOp
				for _, t := range g.tasks {
					ops = appendCoalescedReadOp(ops, xc.slotSize, e.blobHandle, e.blobOff+t.blockOff, t.length, t.dstRef, t.dstOff)
				}
				ioErr := xc.client.ExecOps(ops, store.conf.GetTimeout)
				if !xc.client.HasUncompletedDMA() {
					xc.unpin(e)
				}
				if ioErr != nil {
					recordErr(ioErr)
					return
				}
			}
		}()
	}
	wg.Wait()
	return firstErr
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
		return store.downloadBlockInto(fillCtx, objKey, cbuf, blockLen)
	})
}

func (store *cachedStore) downloadBlockInto(ctx context.Context, key string, cbuf *xdsCPUBuf, blockLen int) error {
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
		return fmt.Errorf("get %s: %w", key, err)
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
		return fmt.Errorf("read %s fully: %v (%d < %d) after %s", key, err, res.n, blockLen, used)
	}
	return nil
}

type unalignedPiece struct {
	sliceID  uint64
	sliceLen int
	sliceOff int
	length   int // multiple of ioUnit, <= slotSize - 2*ioUnit
	dst      *DeviceBuffer
	dstOff   uint64 // multiple of ioUnit
}

func (store *cachedStore) execUnalignedSegs(ctx context.Context, xc *xdsCache, segs []unalignedSeg) error {
	// 1. Coalesce consecutive ioUnit-aligned-destination segments (e.g. non-4K safetensors shards)
	//    and separate sub-sector RMW segments.
	var (
		coalesced []DeviceReadReq
		rmwSegs   []DeviceReadReq
	)
	for _, seg := range segs {
		req := seg.req
		if seg.isRMW {
			rmwSegs = append(rmwSegs, req)
			continue
		}
		if n := len(coalesced); n > 0 {
			last := &coalesced[n-1]
			if last.SliceID == req.SliceID && last.SliceLen == req.SliceLen && last.Dst == req.Dst &&
				last.SliceOff+last.Len == req.SliceOff && last.DstOff+uint64(last.Len) == req.DstOff {
				last.Len += req.Len
				continue
			}
		}
		coalesced = append(coalesced, req)
	}

	// 2. Execute aligned-destination unaligned-source segments via zero-GC wave-batched staging.
	if len(coalesced) > 0 {
		maxPiece := int(alignDownU64(xc.slotSize-2*xc.ioUnit, xc.ioUnit))
		if maxPiece < int(xc.ioUnit) {
			// Fallback for degenerate tiny blockSize <= 2*ioUnit.
			chunkMax := int(xc.slotSize)
			buf := make([]byte, chunkMax)
			for _, req := range coalesced {
				for off := 0; off < req.Len; {
					n := min(req.Len-off, chunkMax)
					if req.SliceID == 0 {
						clear(buf[:n])
					} else if err := store.readSliceToBuf(ctx, xc, req.SliceID, req.SliceLen, req.SliceOff+off, buf[:n]); err != nil {
						return err
					}
					if err := xc.writeDeviceAlignedViaStaging(ctx, req.Dst, req.DstOff+uint64(off), buf[:n]); err != nil {
						return err
					}
					off += n
				}
			}
		} else {
			var pieces []unalignedPiece
			for _, req := range coalesced {
				for off := 0; off < req.Len; {
					n := min(req.Len-off, maxPiece)
					pieces = append(pieces, unalignedPiece{
						sliceID:  req.SliceID,
						sliceLen: req.SliceLen,
						sliceOff: req.SliceOff + off,
						length:   n,
						dst:      req.Dst,
						dstOff:   req.DstOff + uint64(off),
					})
					off += n
				}
			}
			if err := store.execUnalignedPiecesBatched(ctx, xc, pieces); err != nil {
				return err
			}
		}
	}

	// 3. Execute sub-sector RMW segments (non-4K heads/tails) via zero-deadlock batched RMW.
	if len(rmwSegs) > 0 {
		if err := store.execRMWBatch(ctx, xc, rmwSegs); err != nil {
			return err
		}
	}
	return nil
}

type xdsBlockSpec struct {
	key      xdsBlockKey
	objKey   string
	blockLen int
}

// pinOrPopulateBlocks pins cached source blocks and concurrently downloads/populates any missing
// blocks (Rank 1 -> 2 -> 4, releasing Rank 1 & 4 before returning with only Rank 2 pinned).
func (store *cachedStore) pinOrPopulateBlocks(ctx context.Context, xc *xdsCache, blks []xdsBlockSpec) ([]*xdsEntry, error) {
	pinned := make([]*xdsEntry, len(blks))
	var missIdx []int
	for i, b := range blks {
		if e := xc.pin(b.key); e != nil {
			store.cacheHits.Add(1)
			store.cacheHitBytes.Add(float64(b.blockLen))
			pinned[i] = e
		} else {
			store.cacheMiss.Add(1)
			store.cacheMissBytes.Add(float64(b.blockLen))
			missIdx = append(missIdx, i)
		}
	}
	if len(missIdx) == 0 {
		return pinned, nil
	}
	if len(missIdx) == 1 {
		idx := missIdx[0]
		b := blks[idx]
		e, err := store.populateXDSBlock(ctx, xc, b.key, b.objKey, b.blockLen)
		if err != nil {
			if !xc.client.HasUncompletedDMA() {
				xc.unpinAll(pinned)
			}
			return nil, err
		}
		pinned[idx] = e
		return pinned, nil
	}

	maxW := min(store.conf.MaxDownload, xc.cpuPoolCap)
	if maxW < 1 {
		maxW = 1
	}
	workers := min(len(missIdx), maxW)
	workCtx, cancelWork := context.WithCancel(ctx)
	defer cancelWork()

	var (
		wg       sync.WaitGroup
		errMu    sync.Mutex
		firstErr error
	)
	jobs := make(chan int, len(missIdx))
	for _, idx := range missIdx {
		jobs <- idx
	}
	close(jobs)

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for idx := range jobs {
				if workCtx.Err() != nil {
					return
				}
				b := blks[idx]
				e, err := store.populateXDSBlock(workCtx, xc, b.key, b.objKey, b.blockLen)
				if err != nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = err
					}
					errMu.Unlock()
					cancelWork()
					return
				}
				pinned[idx] = e
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		if !xc.client.HasUncompletedDMA() {
			xc.unpinAll(pinned)
		}
		return nil, firstErr
	}
	return pinned, nil
}

type rmwPatch struct {
	inSec    uint64
	length   int
	sliceID  uint64
	sliceLen int
	sliceOff int
}

// execRMWBatch merges sub-sector RMW patches targeting the same ioUnit VRAM sector (skipping
// VRAM read-back whenever patches cover the full sector) and packs up to slotSize/(2*ioUnit)
// sectors into 1 stagingSlot + 1 hugepage CPU buffer (4 batched ExecOps total, deadlock-free).
func (store *cachedStore) execRMWBatch(ctx context.Context, xc *xdsCache, rmwSegs []DeviceReadReq) error {
	ioUnit := xc.ioUnit
	halfSectors := int(xc.slotSize / (2 * ioUnit))
	if halfSectors < 2 {
		// Degenerate tiny blockSize (< 4*ioUnit): safe 1-by-1 fallback.
		return store.execRMWSerial(ctx, xc, rmwSegs)
	}
	halfBytes := uint64(halfSectors) * ioUnit

	type sectorKey struct {
		dst     *DeviceBuffer
		secBase uint64
	}
	type rmwSector struct {
		dst     *DeviceBuffer
		secBase uint64
		patches []rmwPatch
		fullCov bool
	}

	// 1. Split any multi-sector RMW segments and group patches by target (dst, secBase),
	//    preserving exact per-sector input order for overwrite semantics.
	secIdx := make(map[sectorKey]int, len(rmwSegs))
	sectors := make([]rmwSector, 0, len(rmwSegs))
	for _, req := range rmwSegs {
		for off := 0; off < req.Len; {
			curDst := req.DstOff + uint64(off)
			secBase := alignDownU64(curDst, ioUnit)
			inSec := curDst - secBase
			take := min(req.Len-off, int(ioUnit-inSec))
			sk := sectorKey{dst: req.Dst, secBase: secBase}
			idx, ok := secIdx[sk]
			if !ok {
				idx = len(sectors)
				secIdx[sk] = idx
				sectors = append(sectors, rmwSector{dst: req.Dst, secBase: secBase})
			}
			sectors[idx].patches = append(sectors[idx].patches, rmwPatch{
				inSec:    inSec,
				length:   take,
				sliceID:  req.SliceID,
				sliceLen: req.SliceLen,
				sliceOff: req.SliceOff + off,
			})
			off += take
		}
	}

	// Determine full-sector coverage so fully overwritten sectors skip VRAM->staging->CPU readback.
	type span struct{ start, end uint64 }
	var spans []span
	for i := range sectors {
		ps := sectors[i].patches
		if len(ps) == 1 {
			sectors[i].fullCov = ps[0].inSec == 0 && uint64(ps[0].length) == ioUnit
			continue
		}
		spans = spans[:0]
		for _, p := range ps {
			spans = append(spans, span{start: p.inSec, end: p.inSec + uint64(p.length)})
		}
		slices.SortFunc(spans, func(a, b span) int { return cmp.Compare(a.start, b.start) })
		var cov uint64
		for _, sp := range spans {
			if sp.start > cov {
				break
			}
			if sp.end > cov {
				cov = sp.end
			}
		}
		sectors[i].fullCov = cov >= ioUnit
	}

	// 2. Process sectors in waves fitting target sectors + unique source sectors inside 1 cbuf.
	type srcSecKey struct {
		blk    xdsBlockKey
		secOff uint64
	}
	type srcSecSpec struct {
		blkIdx int
		secOff uint64
	}
	type patchSrcPart struct {
		srcSecIdx int
		inSrcOff  int
		dstDelta  int
		length    int
	}
	const maxRMWBlocks = 64

	for pos := 0; pos < len(sectors); {
		blkIdx := make(map[xdsBlockKey]int, 16)
		var blks []xdsBlockSpec
		srcIdx := make(map[srcSecKey]int, 32)
		var srcSecs []srcSecSpec

		waveStart := pos
		for pos < len(sectors) && pos-waveStart < halfSectors {
			sec := &sectors[pos]
			// Count incremental blocks & source sectors required by this target sector.
			var newBlks []xdsBlockSpec
			var newSrcs []srcSecKey
			for _, p := range sec.patches {
				if p.sliceID == 0 {
					continue
				}
				s := sliceForRead(p.sliceID, p.sliceLen, store)
				got := 0
				for got < p.length {
					off := p.sliceOff + got
					indx := s.index(off)
					boff := off % store.conf.BlockSize
					bsize := s.blockSize(indx)
					take := min(p.length-got, bsize-boff)
					bk := xdsBlockKey{sliceID: p.sliceID, indx: uint32(indx)}
					if _, ok := blkIdx[bk]; !ok {
						found := false
						for _, nb := range newBlks {
							if nb.key == bk {
								found = true
								break
							}
						}
						if !found {
							newBlks = append(newBlks, xdsBlockSpec{key: bk, objKey: s.key(indx), blockLen: bsize})
						}
					}
					aStart := alignDownU64(uint64(boff), ioUnit)
					aEnd := alignUpU64(uint64(boff+take), ioUnit)
					for so := aStart; so < aEnd; so += ioUnit {
						ssk := srcSecKey{blk: bk, secOff: so}
						if _, ok := srcIdx[ssk]; !ok {
							found := false
							for _, ns := range newSrcs {
								if ns == ssk {
									found = true
									break
								}
							}
							if !found {
								newSrcs = append(newSrcs, ssk)
							}
						}
					}
					got += take
				}
			}
			if pos > waveStart && (len(srcSecs)+len(newSrcs) > halfSectors || len(blks)+len(newBlks) > maxRMWBlocks) {
				break
			}
			if len(srcSecs)+len(newSrcs) > halfSectors {
				// Single sector exceeds halfSectors (only possible with >halfSectors distinct fragments in 1 4K sector).
				if err := store.execRMWSerialSector(ctx, xc, sec.dst, sec.secBase, sec.patches); err != nil {
					return err
				}
				pos++
				waveStart = pos
				continue
			}
			for _, nb := range newBlks {
				blkIdx[nb.key] = len(blks)
				blks = append(blks, nb)
			}
			for _, ns := range newSrcs {
				srcIdx[ns] = len(srcSecs)
				srcSecs = append(srcSecs, srcSecSpec{blkIdx: blkIdx[ns.blk], secOff: ns.secOff})
			}
			pos++
		}
		if pos == waveStart {
			continue
		}
		wave := sectors[waveStart:pos]

		// Reserve global waveBudget when pinning >=2 blocks (fall back to serial RMW if saturated).
		var waveGrant int
		if len(blks) >= 2 {
			waveGrant = xc.tryAcquireWaveBudget(len(blks))
			if waveGrant < len(blks) {
				if waveGrant > 0 {
					xc.releaseWaveBudget(waveGrant)
				}
				for i := range wave {
					if err := store.execRMWSerialSector(ctx, xc, wave[i].dst, wave[i].secBase, wave[i].patches); err != nil {
						return err
					}
				}
				continue
			}
		}

		// Step A (Rank 1 -> 2): Pin or concurrently populate all source blocks.
		pinned, err := store.pinOrPopulateBlocks(ctx, xc, blks)
		if err != nil {
			xc.releaseWaveBudget(waveGrant)
			return err
		}

		// Step B (Rank 3): Acquire 1 stagingSlot.
		st, err := xc.acquireStagingSlot(ctx)
		if err != nil {
			xc.unpinAll(pinned)
			xc.releaseWaveBudget(waveGrant)
			return err
		}

		// Step C (Rank 4): Acquire 1 hugepage cbuf.
		cbuf, err := xc.acquireCPUBuf(ctx)
		if err != nil {
			xc.releaseStagingSlot(st)
			xc.unpinAll(pinned)
			xc.releaseWaveBudget(waveGrant)
			return err
		}

		cleanup := func(quarantineBuf, quarantineSlot, keepPins bool) {
			if !keepPins && len(pinned) > 0 {
				xc.unpinAll(pinned)
				pinned = nil
			}
			if cbuf != nil {
				if quarantineBuf {
					cbuf.quarantine()
				}
				cbuf.release()
				cbuf = nil
			}
			if !quarantineSlot && st.blob != 0 {
				xc.releaseStagingSlot(st)
				st = xdsStagingSlot{}
			}
			if waveGrant > 0 {
				xc.releaseWaveBudget(waveGrant)
				waveGrant = 0
			}
		}

		// Partition wave so partial sectors occupy [0..partialCnt) and full-coverage sectors [partialCnt..M).
		order := make([]int, 0, len(wave))
		partialCnt := 0
		for i := range wave {
			if !wave[i].fullCov {
				order = append(order, i)
				partialCnt++
			}
		}
		for i := range wave {
			if wave[i].fullCov {
				order = append(order, i)
			}
		}
		m := len(order)

		// ExecOps #1: Copy all partial VRAM sectors -> staging[0 .. partialCnt*ioUnit).
		if partialCnt > 0 {
			vramSaveOps := make([]xdsclient.IOOp, partialCnt)
			for j := 0; j < partialCnt; j++ {
				sec := &wave[order[j]]
				vramSaveOps[j] = xdsclient.IOOp{
					Kind:         xdsclient.OpWrite,
					BlobHandle:   st.blob,
					BlobOffset:   st.off + uint64(j)*ioUnit,
					BufferRef:    sec.dst.Ref,
					BufferOffset: sec.secBase,
					Size:         ioUnit,
				}
			}
			if err := xc.client.ExecOps(vramSaveOps, xc.ioTimeout); err != nil {
				q := xc.client.HasUncompletedDMA()
				cleanup(false, q, q)
				return err
			}
		}

		// ExecOps #2: Read staging partial sectors -> cbuf[0..P*ioUnit) AND all unique source
		// sectors -> cbuf[halfBytes..] in ONE single batched NVMe->CPU ExecOps.
		readOps := make([]xdsclient.IOOp, 0, 1+len(srcSecs))
		if partialCnt > 0 {
			readOps = append(readOps, xdsclient.IOOp{
				Kind:         xdsclient.OpRead,
				BlobHandle:   st.blob,
				BlobOffset:   st.off,
				BufferRef:    cbuf.buf.Ref,
				BufferOffset: 0,
				Size:         uint64(partialCnt) * ioUnit,
			})
		}
		for sIdx, ss := range srcSecs {
			e := pinned[ss.blkIdx]
			readOps = appendCoalescedReadOp(
				readOps, xc.slotSize, e.blobHandle, e.blobOff+ss.secOff, ioUnit,
				cbuf.buf.Ref, halfBytes+uint64(sIdx)*ioUnit,
			)
		}
		if len(readOps) > 0 {
			if err := xc.client.ExecOps(readOps, xc.ioTimeout); err != nil {
				q := xc.client.HasUncompletedDMA()
				cleanup(q, q, q)
				return err
			}
		}
		// Source reads completed: unpin source entries immediately (Rank 2 released).
		xc.unpinAll(pinned)
		pinned = nil

		// CPU Patch step: apply all patches in original input order into cbuf[0..M*ioUnit).
		var parts []patchSrcPart
		for j := 0; j < m; j++ {
			sec := &wave[order[j]]
			secBaseInBuf := uint64(j) * ioUnit
			for _, p := range sec.patches {
				if p.sliceID == 0 {
					clear(cbuf.buf.Data[secBaseInBuf+p.inSec : secBaseInBuf+p.inSec+uint64(p.length)])
					continue
				}
				parts = parts[:0]
				s := sliceForRead(p.sliceID, p.sliceLen, store)
				got := 0
				for got < p.length {
					off := p.sliceOff + got
					indx := s.index(off)
					boff := off % store.conf.BlockSize
					bsize := s.blockSize(indx)
					take := min(p.length-got, bsize-boff)
					bk := xdsBlockKey{sliceID: p.sliceID, indx: uint32(indx)}
					inBlock := 0
					for inBlock < take {
						curBoff := uint64(boff + inBlock)
						so := alignDownU64(curBoff, ioUnit)
						inSec := int(curBoff - so)
						step := min(take-inBlock, int(ioUnit)-inSec)
						parts = append(parts, patchSrcPart{
							srcSecIdx: srcIdx[srcSecKey{blk: bk, secOff: so}],
							inSrcOff:  inSec,
							dstDelta:  got + inBlock,
							length:    step,
						})
						inBlock += step
					}
					got += take
				}
				for _, pt := range parts {
					srcStart := halfBytes + uint64(pt.srcSecIdx)*ioUnit + uint64(pt.inSrcOff)
					dstStart := secBaseInBuf + p.inSec + uint64(pt.dstDelta)
					copy(cbuf.buf.Data[dstStart:dstStart+uint64(pt.length)], cbuf.buf.Data[srcStart:srcStart+uint64(pt.length)])
				}
			}
		}

		// ExecOps #3: Write all M patched sectors from cbuf -> staging in 1 contiguous OpWrite.
		if err := xc.client.ExecOps([]xdsclient.IOOp{{
			Kind:         xdsclient.OpWrite,
			BlobHandle:   st.blob,
			BlobOffset:   st.off,
			BufferRef:    cbuf.buf.Ref,
			BufferOffset: 0,
			Size:         uint64(m) * ioUnit,
		}}, xc.ioTimeout); err != nil {
			q := xc.client.HasUncompletedDMA()
			cleanup(q, q, true)
			return err
		}
		// Release CPU hugepage buffer before final P2P DMA (Rank 4 released).
		cbuf.release()
		cbuf = nil

		// ExecOps #4: Coalesced P2P DMA from staging[0..M*ioUnit) -> target VRAM sectors
		// (contiguous staging offsets auto-coalesce into OpRead / OpReadV!).
		p2pOps := make([]xdsclient.IOOp, 0, m)
		for j := 0; j < m; j++ {
			sec := &wave[order[j]]
			p2pOps = appendCoalescedReadOp(
				p2pOps, xc.slotSize, st.blob, st.off+uint64(j)*ioUnit, ioUnit,
				sec.dst.Ref, sec.secBase,
			)
		}
		if err := xc.client.ExecOps(p2pOps, xc.ioTimeout); err != nil {
			q := xc.client.HasUncompletedDMA()
			cleanup(false, q, true)
			return err
		}

		cleanup(false, false, true)
	}
	return nil
}

func (store *cachedStore) execRMWSerialSector(ctx context.Context, xc *xdsCache, dst *DeviceBuffer, secBase uint64, patches []rmwPatch) error {
	var rmwBuf []byte
	for _, p := range patches {
		if cap(rmwBuf) < p.length {
			rmwBuf = make([]byte, p.length)
		} else {
			rmwBuf = rmwBuf[:p.length]
		}
		if p.sliceID == 0 {
			clear(rmwBuf)
		} else if err := store.readSliceToBuf(ctx, xc, p.sliceID, p.sliceLen, p.sliceOff, rmwBuf); err != nil {
			return err
		}
		if err := xc.writeDeviceSubSectorRMW(ctx, dst, secBase+p.inSec, rmwBuf); err != nil {
			return err
		}
	}
	return nil
}

func (store *cachedStore) execRMWSerial(ctx context.Context, xc *xdsCache, rmwSegs []DeviceReadReq) error {
	var rmwBuf []byte
	for _, req := range rmwSegs {
		for off := 0; off < req.Len; {
			curDst := req.DstOff + uint64(off)
			inSec := curDst - alignDownU64(curDst, xc.ioUnit)
			take := min(req.Len-off, int(xc.ioUnit-inSec))
			if cap(rmwBuf) < take {
				rmwBuf = make([]byte, take)
			} else {
				rmwBuf = rmwBuf[:take]
			}
			if req.SliceID == 0 {
				clear(rmwBuf)
			} else if err := store.readSliceToBuf(ctx, xc, req.SliceID, req.SliceLen, req.SliceOff+off, rmwBuf); err != nil {
				return err
			}
			if err := xc.writeDeviceSubSectorRMW(ctx, req.Dst, curDst, rmwBuf); err != nil {
				return err
			}
			off += take
		}
	}
	return nil
}

// execUnalignedPiecesBatched transfers ioUnit-aligned-destination, unaligned-source pieces using
// in-place hugepage shifting and multi-slot batched NVMe staging with zero Go heap allocations.
// Strictly preserves global DAG order: currentDownload (1) -> Slot/pin (2) -> stagingPool (3) -> CPUBuf (4).
func (store *cachedStore) execUnalignedPiecesBatched(ctx context.Context, xc *xdsCache, pieces []unalignedPiece) error {
	maxWave := min(xc.stagingCap, max(1, xc.cpuPoolCap/2))
	for pos := 0; pos < len(pieces); {
		wantPieces := min(len(pieces)-pos, maxWave)

		// Collect unique source blocks referenced by this wave (at most 2 blocks per piece).
		blkIdx := make(map[xdsBlockKey]int, wantPieces*2)
		var blks []xdsBlockSpec
		addBlocks := func(p unalignedPiece) {
			if p.sliceID == 0 {
				return
			}
			s := sliceForRead(p.sliceID, p.sliceLen, store)
			first := s.index(p.sliceOff)
			last := s.index(p.sliceOff + p.length - 1)
			for idx := first; idx <= last; idx++ {
				bk := xdsBlockKey{sliceID: p.sliceID, indx: uint32(idx)}
				if _, ok := blkIdx[bk]; !ok {
					blkIdx[bk] = len(blks)
					blks = append(blks, xdsBlockSpec{
						key:      bk,
						objKey:   s.key(idx),
						blockLen: s.blockSize(idx),
					})
				}
			}
		}
		for i := 0; i < wantPieces; i++ {
			addBlocks(pieces[pos+i])
		}

		// Reserve global waveBudget before pinning >1 block to guarantee deadlock freedom.
		// On tiny caches where budget < len(blks), fall back to safe single-piece streaming.
		var waveGrant int
		if len(blks) >= 2 {
			waveGrant = xc.tryAcquireWaveBudget(len(blks))
			if waveGrant < len(blks) {
				if waveGrant > 0 {
					xc.releaseWaveBudget(waveGrant)
				}
				// Safe fallback for ultra-tiny caches (< 4 data slots) or saturated wave budget.
				p := pieces[pos]
				pos++
				buf := make([]byte, p.length)
				if p.sliceID != 0 {
					if err := store.readSliceToBuf(ctx, xc, p.sliceID, p.sliceLen, p.sliceOff, buf); err != nil {
						return err
					}
				}
				if err := xc.writeDeviceAlignedViaStaging(ctx, p.dst, p.dstOff, buf); err != nil {
					return err
				}
				continue
			}
		}

		// Pre-step (Rank 1 -> 2): Pin cached blocks and concurrently populate any misses.
		pinned, pinErr := store.pinOrPopulateBlocks(ctx, xc, blks)
		if pinErr != nil {
			xc.releaseWaveBudget(waveGrant)
			return pinErr
		}

		// Acquire 1st staging slot (Rank 3) blocking, then up to wantPieces-1 non-blocking.
		st0, err := xc.acquireStagingSlot(ctx)
		if err != nil {
			xc.unpinAll(pinned)
			xc.releaseWaveBudget(waveGrant)
			return err
		}
		slots := make([]xdsStagingSlot, 1, wantPieces)
		slots[0] = st0
		for len(slots) < wantPieces {
			s, ok := xc.tryAcquireStagingSlot()
			if !ok {
				break
			}
			slots = append(slots, s)
		}

		// Acquire 1st CPU hugepage buffer (Rank 4) blocking, then up to len(slots)-1 non-blocking.
		cb0, err := xc.acquireCPUBuf(ctx)
		if err != nil {
			for _, s := range slots {
				xc.releaseStagingSlot(s)
			}
			xc.unpinAll(pinned)
			xc.releaseWaveBudget(waveGrant)
			return err
		}
		cbufs := make([]*xdsCPUBuf, 1, len(slots))
		cbufs[0] = cb0
		for len(cbufs) < len(slots) {
			cb, ok := xc.tryAcquireCPUBuf()
			if !ok {
				break
			}
			cbufs = append(cbufs, cb)
		}
		// Release any excess staging slots we didn't get CPU buffers for.
		for i := len(cbufs); i < len(slots); i++ {
			xc.releaseStagingSlot(slots[i])
		}
		w := len(cbufs)
		slots = slots[:w]
		wave := pieces[pos : pos+w]
		pos += w

		releaseAll := func(quarantineBufs, quarantineSlots, keepPins bool) {
			if !keepPins {
				xc.unpinAll(pinned)
			}
			for _, cb := range cbufs {
				if quarantineBufs {
					cb.quarantine()
				}
				cb.release()
			}
			if !quarantineSlots {
				for _, s := range slots {
					xc.releaseStagingSlot(s)
				}
			}
			xc.releaseWaveBudget(waveGrant)
		}

		// Wave Step 1: Batched read of Part 1 source envelopes directly into hugepage cbufs.
		type partInfo struct {
			delta1 int
			t1     int
			t2     int
			off2   uint64
			e2     *xdsEntry
		}
		infos := make([]partInfo, w)
		readOps1 := make([]xdsclient.IOOp, 0, w)
		needPart2 := false
		for i, p := range wave {
			if p.sliceID == 0 {
				clear(cbufs[i].buf.Data[:p.length])
				continue
			}
			s := sliceForRead(p.sliceID, p.sliceLen, store)
			idx1 := s.index(p.sliceOff)
			boff1 := p.sliceOff % store.conf.BlockSize
			bsize1 := s.blockSize(idx1)
			t1 := min(p.length, bsize1-boff1)
			e1 := pinned[blkIdx[xdsBlockKey{sliceID: p.sliceID, indx: uint32(idx1)}]]

			aStart1 := alignDownU64(uint64(boff1), xc.ioUnit)
			aEnd1 := alignUpU64(uint64(boff1+t1), xc.ioUnit)
			readOps1 = append(readOps1, xdsclient.IOOp{
				Kind:         xdsclient.OpRead,
				BlobHandle:   e1.blobHandle,
				BlobOffset:   e1.blobOff + aStart1,
				BufferRef:    cbufs[i].buf.Ref,
				BufferOffset: 0,
				Size:         aEnd1 - aStart1,
			})
			info := partInfo{delta1: int(uint64(boff1) - aStart1), t1: t1}
			if t1 < p.length {
				info.t2 = p.length - t1
				info.off2 = alignUpU64(uint64(t1), xc.ioUnit)
				info.e2 = pinned[blkIdx[xdsBlockKey{sliceID: p.sliceID, indx: uint32(idx1 + 1)}]]
				needPart2 = true
			}
			infos[i] = info
		}

		if len(readOps1) > 0 {
			if err := xc.client.ExecOps(readOps1, xc.ioTimeout); err != nil {
				q := xc.client.HasUncompletedDMA()
				releaseAll(q, false, q)
				return err
			}
		}

		// In-place shift Part 1 left to offset 0 inside each hugepage (parallel when w > 1).
		shiftPart1 := func(i int) {
			if wave[i].sliceID == 0 || infos[i].delta1 == 0 {
				return
			}
			copy(cbufs[i].buf.Data[:infos[i].t1], cbufs[i].buf.Data[infos[i].delta1:infos[i].delta1+infos[i].t1])
		}
		if w > 1 {
			var swg sync.WaitGroup
			for i := 0; i < w; i++ {
				if wave[i].sliceID == 0 || infos[i].delta1 == 0 {
					continue
				}
				swg.Add(1)
				go func(idx int) {
					defer swg.Done()
					shiftPart1(idx)
				}(i)
			}
			swg.Wait()
		} else {
			shiftPart1(0)
		}

		// Wave Step 1b: For any pieces crossing a 4 MiB block boundary, read Part 2 into
		// cbuf[off2:] (zero overlap with shifted Part 1 in [0:t1]) and shift left in-place.
		if needPart2 {
			readOps2 := make([]xdsclient.IOOp, 0, w)
			for i := 0; i < w; i++ {
				if infos[i].t2 == 0 {
					continue
				}
				aLen2 := alignUpU64(uint64(infos[i].t2), xc.ioUnit)
				readOps2 = append(readOps2, xdsclient.IOOp{
					Kind:         xdsclient.OpRead,
					BlobHandle:   infos[i].e2.blobHandle,
					BlobOffset:   infos[i].e2.blobOff,
					BufferRef:    cbufs[i].buf.Ref,
					BufferOffset: infos[i].off2,
					Size:         aLen2,
				})
			}
			if err := xc.client.ExecOps(readOps2, xc.ioTimeout); err != nil {
				q := xc.client.HasUncompletedDMA()
				releaseAll(q, false, q)
				return err
			}
			for i := 0; i < w; i++ {
				if infos[i].t2 == 0 {
					continue
				}
				off2 := int(infos[i].off2)
				copy(cbufs[i].buf.Data[infos[i].t1:infos[i].t1+infos[i].t2], cbufs[i].buf.Data[off2:off2+infos[i].t2])
			}
		}

		// Source block reads finished cleanly: unpin source entries immediately (Rank 2 released).
		xc.unpinAll(pinned)
		pinned = nil

		// Wave Step 2: Single batched write from hugepages -> K staging NVMe slots.
		writeOps := make([]xdsclient.IOOp, w)
		for i, p := range wave {
			writeOps[i] = xdsclient.IOOp{
				Kind:         xdsclient.OpWrite,
				BlobHandle:   slots[i].blob,
				BlobOffset:   slots[i].off,
				BufferRef:    cbufs[i].buf.Ref,
				BufferOffset: 0,
				Size:         uint64(p.length),
			}
		}
		if err := xc.client.ExecOps(writeOps, xc.ioTimeout); err != nil {
			q := xc.client.HasUncompletedDMA()
			releaseAll(q, q, true)
			return err
		}
		// Release CPU buffers immediately before P2P read wave (Rank 4 released).
		for _, cb := range cbufs {
			cb.release()
		}
		cbufs = nil

		// Wave Step 3: Single batched P2P DMA read from K staging NVMe slots -> device VRAM.
		p2pOps := make([]xdsclient.IOOp, w)
		for i, p := range wave {
			p2pOps[i] = xdsclient.IOOp{
				Kind:         xdsclient.OpRead,
				BlobHandle:   slots[i].blob,
				BlobOffset:   slots[i].off,
				BufferRef:    p.dst.Ref,
				BufferOffset: p.dstOff,
				Size:         uint64(p.length),
			}
		}
		if err := xc.client.ExecOps(p2pOps, xc.ioTimeout); err != nil {
			q := xc.client.HasUncompletedDMA()
			releaseAll(false, q, true)
			return err
		}

		releaseAll(false, false, true)
	}
	return nil
}

func (store *cachedStore) readSliceToBuf(ctx context.Context, xc *xdsCache, sliceID uint64, sliceLen, sliceOff int, dst []byte) error {
	s := sliceForRead(sliceID, sliceLen, store)
	got := 0
	for got < len(dst) {
		off := sliceOff + got
		if off >= sliceLen {
			return io.ErrUnexpectedEOF
		}
		indx := s.index(off)
		boff := off % store.conf.BlockSize
		bsize := s.blockSize(indx)
		take := min(len(dst)-got, bsize-boff)
		bk := xdsBlockKey{sliceID: sliceID, indx: uint32(indx)}

		e := xc.pin(bk)
		if e != nil {
			store.cacheHits.Add(1)
			store.cacheHitBytes.Add(float64(take))
		} else {
			store.cacheMiss.Add(1)
			store.cacheMissBytes.Add(float64(take))
			var err error
			e, err = store.populateXDSBlock(ctx, xc, bk, s.key(indx), bsize)
			if err != nil {
				return err
			}
		}
		quarantined, err := xc.readEntryCPU(ctx, e, boff, dst[got:got+take])
		if !quarantined {
			xc.unpin(e)
		}
		if err != nil {
			return err
		}
		got += take
	}
	return nil
}

var _ DeviceStore = (*cachedStore)(nil)
