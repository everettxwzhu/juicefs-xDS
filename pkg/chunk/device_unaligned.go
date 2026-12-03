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
	"io"
	"math/bits"
	"slices"
	"sync"
	"syscall"

	"github.com/juicedata/juicefs/pkg/xdsclient"
)

type xdsBlockSpec struct {
	key      xdsBlockKey
	objKey   string
	blockLen int
}

type unalignedPiece struct {
	sliceID  uint64
	sliceLen int
	sliceOff int
	length   int // multiple of ioUnit, <= slotSize - 2*ioUnit
	dst      *DeviceBuffer
	dstOff   uint64 // multiple of ioUnit
}

type rmwPatch struct {
	inSec    uint64
	length   int
	sliceID  uint64
	sliceLen int
	sliceOff int
}

const rmwLockStripes = 256 // 4 * 64 bits

// dstSectorLocks coordinates target physical VRAM sectors across all device-write paths:
// aligned/unaligned-aligned-dst DMA take shared RLock, while RMW takes exclusive Lock
// (global DAG Rank 2.5: after cache pin, before stagingCh / CPUBuf).
// Strictly ascending stripe acquisition guarantees zero deadlocks and zero contention
// between concurrent aligned hot reads.
var dstSectorLocks [rmwLockStripes]sync.RWMutex

type dstStripeMask [4]uint64

func (m *dstStripeMask) addRange(physStart, length, ioUnit uint64) {
	if length == 0 || ioUnit == 0 {
		return
	}
	firstSec := physStart / ioUnit
	lastSec := (physStart + length - 1) / ioUnit
	if lastSec-firstSec+1 >= rmwLockStripes {
		*m = dstStripeMask{^uint64(0), ^uint64(0), ^uint64(0), ^uint64(0)}
		return
	}
	for sec := firstSec; sec <= lastSec; sec++ {
		idx := sec % rmwLockStripes
		m[idx>>6] |= 1 << (idx & 63)
	}
}

func (m dstStripeMask) lockAll(exclusive bool) {
	if m == (dstStripeMask{}) {
		return
	}
	for w := 0; w < 4; w++ {
		for b := m[w]; b != 0; b &= b - 1 {
			s := w*64 + bits.TrailingZeros64(b)
			if exclusive {
				dstSectorLocks[s].Lock()
			} else {
				dstSectorLocks[s].RLock()
			}
		}
	}
}

func (m dstStripeMask) unlockAll(exclusive bool) {
	if m == (dstStripeMask{}) {
		return
	}
	for w := 3; w >= 0; w-- {
		for b := m[w]; b != 0; {
			pos := 63 - bits.LeadingZeros64(b)
			b &^= 1 << pos
			s := w*64 + pos
			if exclusive {
				dstSectorLocks[s].Unlock()
			} else {
				dstSectorLocks[s].RUnlock()
			}
		}
	}
}

func (m dstStripeMask) rlock()   { m.lockAll(false) }
func (m dstStripeMask) runlock() { m.unlockAll(false) }
func (m dstStripeMask) lock()    { m.lockAll(true) }
func (m dstStripeMask) unlock()  { m.unlockAll(true) }

func (store *cachedStore) execUnalignedSegs(ctx context.Context, xc *xdsCache, segs []unalignedSeg) error {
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

	if len(coalesced) > 0 {
		if err := store.execUnalignedAlignedDst(ctx, xc, coalesced); err != nil {
			return err
		}
	}
	if len(rmwSegs) > 0 {
		if err := store.execRMWBatch(ctx, xc, rmwSegs); err != nil {
			return err
		}
	}
	return nil
}

// execUnalignedAlignedDst transfers ioUnit-aligned-destination, unaligned-source ranges via
// zero-GC in-place hugepage shifting and single-slot NVMe staging (100% vendor-agnostic).
// Source misses are pre-populated concurrently under waveBudget; global DAG order is strictly
// preserved: currentDownload (1) -> Slot/pin (2) -> stagingCh (3) -> CPUBuf (4).
func (store *cachedStore) execUnalignedAlignedDst(ctx context.Context, xc *xdsCache, reqs []DeviceReadReq) error {
	maxPiece := int(alignDownU64(xc.slotSize-2*xc.ioUnit, xc.ioUnit))
	if maxPiece < int(xc.ioUnit) {
		buf := make([]byte, xc.slotSize)
		for _, req := range reqs {
			if err := store.execAlignedDstFallback(ctx, xc, req, buf); err != nil {
				return err
			}
		}
		return nil
	}

	var pieces []unalignedPiece
	for _, req := range reqs {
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

	const maxWaveBlocks = 32
	for pos := 0; pos < len(pieces); {
		if err := ctx.Err(); err != nil {
			return err
		}
		waveGrant := xc.tryAcquireWaveBudget(maxWaveBlocks)
		maxBlks := max(1, waveGrant)
		blkIdx := make(map[xdsBlockKey]int, min(len(pieces)-pos, maxBlks)*2)
		var blks []xdsBlockSpec

		waveStart := pos
		for pos < len(pieces) {
			p := pieces[pos]
			var newBlks []xdsBlockSpec
			if p.sliceID != 0 {
				s := sliceForRead(p.sliceID, p.sliceLen, store)
				first := s.index(p.sliceOff)
				last := s.index(p.sliceOff + p.length - 1)
				for idx := first; idx <= last; idx++ {
					bk := xdsBlockKey{sliceID: p.sliceID, indx: uint32(idx)}
					if _, ok := blkIdx[bk]; !ok {
						newBlks = append(newBlks, xdsBlockSpec{key: bk, objKey: s.key(idx), blockLen: s.blockSize(idx)})
					}
				}
			}
			if len(blks)+len(newBlks) > maxBlks {
				break
			}
			for _, nb := range newBlks {
				blkIdx[nb.key] = len(blks)
				blks = append(blks, nb)
			}
			pos++
		}

		// Tiny-cache / saturated-budget fallback for a single block-crossing piece.
		if pos == waveStart {
			xc.releaseWaveBudget(waveGrant)
			p := pieces[pos]
			pos++
			if err := store.execAlignedDstFallback(ctx, xc, DeviceReadReq{
				SliceID: p.sliceID, SliceLen: p.sliceLen, SliceOff: p.sliceOff,
				Len: p.length, Dst: p.dst, DstOff: p.dstOff,
			}, make([]byte, p.length)); err != nil {
				return err
			}
			continue
		}

		// Release unused waveBudget tokens immediately (0 or 1 pinned block never needs budget).
		needBudget := 0
		if len(blks) >= 2 {
			needBudget = len(blks)
		}
		if waveGrant > needBudget {
			xc.releaseWaveBudget(waveGrant - needBudget)
			waveGrant = needBudget
		}

		wave := pieces[waveStart:pos]
		if err := store.execUnalignedWave(ctx, xc, wave, blks, blkIdx); err != nil {
			xc.releaseWaveBudget(waveGrant)
			return err
		}
		xc.releaseWaveBudget(waveGrant)
	}
	return nil
}

func (store *cachedStore) execUnalignedWave(ctx context.Context, xc *xdsCache, wave []unalignedPiece, blks []xdsBlockSpec, blkIdx map[xdsBlockKey]int) error {
	pinned, err := store.pinOrPopulateBlocks(ctx, xc, blks)
	if err != nil {
		return err
	}
	var dstMask dstStripeMask
	for i := range wave {
		dstMask.addRange(uint64(wave[i].dst.Ptr)+wave[i].dstOff, uint64(wave[i].length), xc.ioUnit)
	}
	dstMask.rlock()
	dstLocked := true
	st, err := xc.acquireStagingSlot(ctx)
	if err != nil {
		dstMask.runlock()
		xc.unpinAll(pinned)
		return err
	}
	cbuf, err := xc.acquireCPUBuf(ctx)
	if err != nil {
		xc.releaseStagingSlot(st)
		dstMask.runlock()
		xc.unpinAll(pinned)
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
		if dstLocked {
			dstMask.runlock()
			dstLocked = false
		}
	}

	for _, p := range wave {
		if p.sliceID == 0 {
			clear(cbuf.buf.Data[:p.length])
		} else {
			s := sliceForRead(p.sliceID, p.sliceLen, store)
			idx1 := s.index(p.sliceOff)
			boff1 := p.sliceOff % store.conf.BlockSize
			t1 := min(p.length, s.blockSize(idx1)-boff1)
			e1 := pinned[blkIdx[xdsBlockKey{sliceID: p.sliceID, indx: uint32(idx1)}]]

			aStart1 := alignDownU64(uint64(boff1), xc.ioUnit)
			aEnd1 := alignUpU64(uint64(boff1+t1), xc.ioUnit)
			if err := xc.client.ExecOps([]xdsclient.IOOp{{
				Kind:         xdsclient.OpRead,
				BlobHandle:   e1.blobHandle,
				BlobOffset:   e1.blobOff + aStart1,
				BufferRef:    cbuf.buf.Ref,
				BufferOffset: 0,
				Size:         aEnd1 - aStart1,
			}}, xc.ioTimeout); err != nil {
				q := xc.client.HasUncompletedDMA()
				cleanup(q, false, q)
				return err
			}
			if delta1 := int(uint64(boff1) - aStart1); delta1 > 0 {
				copy(cbuf.buf.Data[:t1], cbuf.buf.Data[delta1:delta1+t1])
			}
			if t1 < p.length {
				t2 := p.length - t1
				off2 := alignUpU64(uint64(t1), xc.ioUnit)
				e2 := pinned[blkIdx[xdsBlockKey{sliceID: p.sliceID, indx: uint32(idx1 + 1)}]]
				if err := xc.client.ExecOps([]xdsclient.IOOp{{
					Kind:         xdsclient.OpRead,
					BlobHandle:   e2.blobHandle,
					BlobOffset:   e2.blobOff,
					BufferRef:    cbuf.buf.Ref,
					BufferOffset: off2,
					Size:         alignUpU64(uint64(t2), xc.ioUnit),
				}}, xc.ioTimeout); err != nil {
					q := xc.client.HasUncompletedDMA()
					cleanup(q, false, q)
					return err
				}
				copy(cbuf.buf.Data[t1:t1+t2], cbuf.buf.Data[off2:off2+uint64(t2)])
			}
		}

		if err := xc.client.ExecOps([]xdsclient.IOOp{{
			Kind:         xdsclient.OpWrite,
			BlobHandle:   st.blob,
			BlobOffset:   st.off,
			BufferRef:    cbuf.buf.Ref,
			BufferOffset: 0,
			Size:         uint64(p.length),
		}}, xc.ioTimeout); err != nil {
			q := xc.client.HasUncompletedDMA()
			cleanup(q, q, false)
			return err
		}
		if err := xc.client.ExecOps([]xdsclient.IOOp{{
			Kind:         xdsclient.OpRead,
			BlobHandle:   st.blob,
			BlobOffset:   st.off,
			BufferRef:    p.dst.Ref,
			BufferOffset: p.dstOff,
			Size:         uint64(p.length),
		}}, xc.ioTimeout); err != nil {
			q := xc.client.HasUncompletedDMA()
			cleanup(false, q, false)
			return err
		}
	}

	cleanup(false, false, false)
	return nil
}

func (store *cachedStore) execAlignedDstFallback(ctx context.Context, xc *xdsCache, req DeviceReadReq, buf []byte) error {
	for off := 0; off < req.Len; {
		n := min(req.Len-off, len(buf))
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
	return nil
}

// pinOrPopulateBlocks pins cached source blocks and concurrently downloads/populates any missing
// blocks (Rank 1 -> 2 -> 4, releasing Rank 1 & 4 before returning with only Rank 2 pinned).
func (store *cachedStore) pinOrPopulateBlocks(ctx context.Context, xc *xdsCache, blks []xdsBlockSpec) ([]*xdsEntry, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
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

	maxW := max(1, min(store.conf.MaxDownload, xc.cpuPoolCap))
	workers := min(len(missIdx), maxW)
	workCtx, cancelWork := context.WithCancel(ctx)
	defer cancelWork()

	var (
		wg       sync.WaitGroup
		errMu    sync.Mutex
		firstErr error
	)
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
				if err := workCtx.Err(); err != nil {
					recordErr(err)
					return
				}
				b := blks[idx]
				e, err := store.populateXDSBlock(workCtx, xc, b.key, b.objKey, b.blockLen)
				if err != nil {
					recordErr(err)
					return
				}
				pinned[idx] = e
			}
		}()
	}
	wg.Wait()
	if firstErr == nil {
		if err := ctx.Err(); err != nil {
			firstErr = err
		}
	}
	if firstErr == nil {
		for _, e := range pinned {
			if e == nil {
				firstErr = context.Canceled
				break
			}
		}
	}
	if firstErr != nil {
		if !xc.client.HasUncompletedDMA() {
			xc.unpinAll(pinned)
		}
		return nil, firstErr
	}
	return pinned, nil
}

// execRMWBatch merges sub-sector RMW patches targeting the same ioUnit VRAM sector (skipping
// VRAM read-back whenever patches cover the full sector) and packs up to slotSize/(2*ioUnit)
// sectors into 1 stagingSlot + 1 hugepage CPU buffer (4 batched ExecOps total, deadlock-free).
func (store *cachedStore) execRMWBatch(ctx context.Context, xc *xdsCache, rmwSegs []DeviceReadReq) error {
	ioUnit := xc.ioUnit
	type rmwSector struct {
		dst      *DeviceBuffer
		secBase  uint64
		physBase uint64
		patches  []rmwPatch
		fullCov  bool
	}

	// 1. Split any multi-sector RMW segments and group patches by target physical VRAM sector
	//    (uint64(dst.Ptr)+secBase) so aliased registrations hitting the same physical sector merge
	//    instead of racing, preserving exact per-sector input order for overwrite semantics.
	secIdx := make(map[uint64]int, len(rmwSegs))
	sectors := make([]rmwSector, 0, len(rmwSegs))
	for _, req := range rmwSegs {
		for off := 0; off < req.Len; {
			curDst := req.DstOff + uint64(off)
			secBase := alignDownU64(curDst, ioUnit)
			inSec := curDst - secBase
			take := min(req.Len-off, int(ioUnit-inSec))
			physBase := uint64(req.Dst.Ptr) + secBase
			idx, ok := secIdx[physBase]
			if !ok {
				idx = len(sectors)
				secIdx[physBase] = idx
				sectors = append(sectors, rmwSector{dst: req.Dst, secBase: secBase, physBase: physBase})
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

	halfSectors := int(xc.slotSize / (2 * ioUnit))
	if halfSectors < 2 {
		for i := range sectors {
			if err := store.execRMWSerialSector(ctx, xc, sectors[i].dst, sectors[i].secBase, sectors[i].patches); err != nil {
				return err
			}
		}
		return nil
	}
	halfBytes := uint64(halfSectors) * ioUnit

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
	const maxRMWBlocks = 64

	for pos := 0; pos < len(sectors); {
		if err := ctx.Err(); err != nil {
			return err
		}
		blkIdx := make(map[xdsBlockKey]int, 16)
		var blks []xdsBlockSpec
		srcIdx := make(map[srcSecKey]int, 32)
		var srcSecs []srcSecSpec

		waveStart := pos
		for pos < len(sectors) && pos-waveStart < halfSectors {
			sec := &sectors[pos]
			// Never pack two sub-sector-shifted overlapping physical sectors into the same wave.
			overlapsWave := false
			for k := waveStart; k < pos; k++ {
				prev := sectors[k].physBase
				if sec.physBase < prev+ioUnit && prev < sec.physBase+ioUnit {
					overlapsWave = true
					break
				}
			}
			if overlapsWave {
				break
			}
			var newBlks []xdsBlockSpec
			var newSrcs []srcSecKey
			for _, p := range sec.patches {
				if p.sliceID == 0 {
					continue
				}
				s := sliceForRead(p.sliceID, p.sliceLen, store)
				for got := 0; got < p.length; {
					off := p.sliceOff + got
					indx := s.index(off)
					boff := off % store.conf.BlockSize
					bsize := s.blockSize(indx)
					take := min(p.length-got, bsize-boff)
					bk := xdsBlockKey{sliceID: p.sliceID, indx: uint32(indx)}
					if _, ok := blkIdx[bk]; !ok {
						if !slices.ContainsFunc(newBlks, func(nb xdsBlockSpec) bool { return nb.key == bk }) {
							newBlks = append(newBlks, xdsBlockSpec{key: bk, objKey: s.key(indx), blockLen: bsize})
						}
					}
					for so := alignDownU64(uint64(boff), ioUnit); so < alignUpU64(uint64(boff+take), ioUnit); so += ioUnit {
						ssk := srcSecKey{blk: bk, secOff: so}
						if _, ok := srcIdx[ssk]; !ok && !slices.Contains(newSrcs, ssk) {
							newSrcs = append(newSrcs, ssk)
						}
					}
					got += take
				}
			}
			if pos > waveStart && (len(srcSecs)+len(newSrcs) > halfSectors || len(blks)+len(newBlks) > maxRMWBlocks) {
				break
			}
			if len(srcSecs)+len(newSrcs) > halfSectors {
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

		var waveGrant int
		if len(blks) >= 2 {
			waveGrant = xc.tryAcquireWaveBudget(len(blks))
			if waveGrant < len(blks) {
				xc.releaseWaveBudget(waveGrant)
				for i := range wave {
					if err := store.execRMWSerialSector(ctx, xc, wave[i].dst, wave[i].secBase, wave[i].patches); err != nil {
						return err
					}
				}
				continue
			}
		}

		// Rank 1 -> 2 -> 2.5 -> 3 -> 4 resource acquisition.
		pinned, err := store.pinOrPopulateBlocks(ctx, xc, blks)
		if err != nil {
			xc.releaseWaveBudget(waveGrant)
			return err
		}
		var rmwMask dstStripeMask
		for i := range wave {
			rmwMask.addRange(wave[i].physBase, ioUnit, ioUnit)
		}
		rmwMask.lock()
		rmwLocked := true
		st, err := xc.acquireStagingSlot(ctx)
		if err != nil {
			rmwMask.unlock()
			xc.unpinAll(pinned)
			xc.releaseWaveBudget(waveGrant)
			return err
		}
		cbuf, err := xc.acquireCPUBuf(ctx)
		if err != nil {
			xc.releaseStagingSlot(st)
			rmwMask.unlock()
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
			if rmwLocked {
				rmwMask.unlock()
				rmwLocked = false
			}
			if waveGrant > 0 {
				xc.releaseWaveBudget(waveGrant)
				waveGrant = 0
			}
		}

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

		// ExecOps #1: Copy partial VRAM sectors -> staging[0 .. partialCnt*ioUnit).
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

		// ExecOps #2: Read staging partial sectors -> cbuf[0..P*ioUnit) AND source sectors -> cbuf[halfBytes..].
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
		xc.unpinAll(pinned)
		pinned = nil

		// CPU Patch step: apply patches directly from cbuf[halfBytes..] into cbuf[0..M*ioUnit).
		for j := 0; j < m; j++ {
			sec := &wave[order[j]]
			secBaseInBuf := uint64(j) * ioUnit
			for _, p := range sec.patches {
				if p.sliceID == 0 {
					clear(cbuf.buf.Data[secBaseInBuf+p.inSec : secBaseInBuf+p.inSec+uint64(p.length)])
					continue
				}
				s := sliceForRead(p.sliceID, p.sliceLen, store)
				for got := 0; got < p.length; {
					off := p.sliceOff + got
					indx := s.index(off)
					boff := off % store.conf.BlockSize
					take := min(p.length-got, s.blockSize(indx)-boff)
					bk := xdsBlockKey{sliceID: p.sliceID, indx: uint32(indx)}
					for inBlock := 0; inBlock < take; {
						curBoff := uint64(boff + inBlock)
						so := alignDownU64(curBoff, ioUnit)
						inSec := curBoff - so
						step := min(take-inBlock, int(ioUnit-inSec))
						srcStart := halfBytes + uint64(srcIdx[srcSecKey{blk: bk, secOff: so}])*ioUnit + inSec
						dstStart := secBaseInBuf + p.inSec + uint64(got+inBlock)
						copy(cbuf.buf.Data[dstStart:dstStart+uint64(step)], cbuf.buf.Data[srcStart:srcStart+uint64(step)])
						inBlock += step
					}
					got += take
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
		cbuf.release()
		cbuf = nil

		// ExecOps #4: Coalesced P2P DMA from staging[0..M*ioUnit) -> target VRAM sectors.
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

func (store *cachedStore) readSliceToBuf(ctx context.Context, xc *xdsCache, sliceID uint64, sliceLen, sliceOff int, dst []byte) error {
	s := sliceForRead(sliceID, sliceLen, store)
	for got := 0; got < len(dst); {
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

// writeDeviceAlignedViaStaging transfers aligned data to device memory using CPU hugepage ->
// staging NVMe slot -> P2P DMA (100% vendor-agnostic fallback for tiny-cache/blockSize cases).
func (c *xdsCache) writeDeviceAlignedViaStaging(ctx context.Context, dst *DeviceBuffer, dstOff uint64, data []byte) error {
	if len(data) == 0 {
		return nil
	}
	if dstOff%c.ioUnit != 0 || uint64(len(data))%c.ioUnit != 0 {
		return syscall.EINVAL
	}
	var dstMask dstStripeMask
	dstMask.addRange(uint64(dst.Ptr)+dstOff, uint64(len(data)), c.ioUnit)
	dstMask.rlock()
	defer dstMask.runlock()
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
		n := min(uint64(len(data))-off, c.slotSize)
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

// writeDeviceSubSectorRMW updates a sub-ioUnit byte span inside one ioUnit-aligned VRAM sector
// without altering adjacent bytes, using purely xDS P2P DMA (no vendor API).
func (c *xdsCache) writeDeviceSubSectorRMW(ctx context.Context, dst *DeviceBuffer, dstOff uint64, data []byte) error {
	if len(data) == 0 {
		return nil
	}
	sectorBase := alignDownU64(dstOff, c.ioUnit)
	inSector := dstOff - sectorBase
	if inSector+uint64(len(data)) > c.ioUnit || sectorBase+c.ioUnit > dst.Size {
		return syscall.EINVAL
	}
	var rmwMask dstStripeMask
	rmwMask.addRange(uint64(dst.Ptr)+sectorBase, c.ioUnit, c.ioUnit)
	rmwMask.lock()
	defer rmwMask.unlock()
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

	exec1 := func(op xdsclient.IOOp, usesCPU bool) error {
		if err := c.client.ExecOps([]xdsclient.IOOp{op}, c.ioTimeout); err != nil {
			if c.client.HasUncompletedDMA() {
				if usesCPU {
					cbuf.quarantine()
				}
				quarantineStage = true
			}
			return err
		}
		return nil
	}
	if err := exec1(xdsclient.IOOp{Kind: xdsclient.OpWrite, BlobHandle: st.blob, BlobOffset: st.off, BufferRef: dst.Ref, BufferOffset: sectorBase, Size: c.ioUnit}, false); err != nil {
		return err
	}
	if err := exec1(xdsclient.IOOp{Kind: xdsclient.OpRead, BlobHandle: st.blob, BlobOffset: st.off, BufferRef: cbuf.buf.Ref, BufferOffset: 0, Size: c.ioUnit}, true); err != nil {
		return err
	}
	copy(cbuf.buf.Data[inSector:inSector+uint64(len(data))], data)
	if err := exec1(xdsclient.IOOp{Kind: xdsclient.OpWrite, BlobHandle: st.blob, BlobOffset: st.off, BufferRef: cbuf.buf.Ref, BufferOffset: 0, Size: c.ioUnit}, true); err != nil {
		return err
	}
	return exec1(xdsclient.IOOp{Kind: xdsclient.OpRead, BlobHandle: st.blob, BlobOffset: st.off, BufferRef: dst.Ref, BufferOffset: sectorBase, Size: c.ioUnit}, false)
}
