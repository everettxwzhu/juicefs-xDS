//go:build linux && cgo && xds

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

package xdsclient

/*
#cgo CFLAGS: -std=gnu11 -O3 -D_GNU_SOURCE -DXDS_ENABLE_HOTPATH_PROFILING=0 -I${SRCDIR}/../../xDS/include -I${SRCDIR}/../../xDS/src/client -I${SRCDIR}/../../xDS/kernels/include -I${SRCDIR}/../../xDS/kernels/user/include
#cgo LDFLAGS: -pthread -lrt -ldl

#include <stdint.h>
#include <stdlib.h>
#include "xds/client.h"
#include "xds/control_protocol.h"
#include "xds/shm_queue.h"
#include "xds_batch_linux.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"
)

// ErrUnsupported indicates xDS support is not compiled in for the current platform/build.
var ErrUnsupported = errors.New("xds client is not supported on this platform")

// ErrClosed indicates the xDS client has been closed.
var ErrClosed = errors.New("xds client is closed")

// ErrTimeout indicates an xDS I/O operation exceeded its deadline.
var ErrTimeout = fmt.Errorf("xds io: %w", syscall.ETIMEDOUT)

// Capability bits mirrored from xds/control_protocol.h.
const (
	CapGPUDirect      uint64 = C.XDS_CTRL_CAP_GPU_DIRECT
	CapWorkerPoll     uint64 = C.XDS_CTRL_CAP_WORKER_POLL
	CapCPUBufferAlloc uint64 = C.XDS_CTRL_CAP_CPU_BUFFER_ALLOC
)

// OpKind identifies an xDS data-plane I/O operation.
type OpKind uint32

const (
	OpRead   OpKind = C.JFS_XDS_OP_READ
	OpWrite  OpKind = C.JFS_XDS_OP_WRITE
	OpReadV  OpKind = C.JFS_XDS_OP_READV
	OpWriteV OpKind = C.JFS_XDS_OP_WRITEV
)

// Config configures a connection to an unmodified standalone xds_service instance.
type Config struct {
	ServiceName    string
	Rank           uint32
	WorldSize      uint32
	RequireDirect  bool
	QueueDepth     int
	ConnectTimeout time.Duration
}

// Metadata holds negotiated service parameters from xDS HELLO handshake.
type Metadata struct {
	Capabilities      uint64
	BlobSizeBytes     uint64
	IOUnitSize        uint64
	CapacityBytes     uint64
	GPUBufferSize     uint64
	QueueID           uint32
	WorkerID          uint32
	ServiceGeneration uint64
}

// CPUBuffer is an xDS shared hugepage DMA buffer mapped into both client and xds_service.
type CPUBuffer struct {
	Ref  uint64
	Addr unsafe.Pointer
	Data []byte
}

// BufferSlice describes one contiguous region inside a registered xDS CPU or device buffer.
type BufferSlice struct {
	BufferRef uint64
	Offset    uint64
	Length    uint64
}

// IOOp describes a single asynchronous xDS read, write, readv, or writev operation.
type IOOp struct {
	Kind         OpKind
	BlobHandle   uintptr
	BlobOffset   uint64
	BufferRef    uint64        // scalar Read/Write target or source
	BufferOffset uint64        // scalar Read/Write offset
	Size         uint64        // scalar byte size (computed automatically for ReadV/WriteV)
	Slices       []BufferSlice // vector slices for ReadV/WriteV
}

type batchReq struct {
	ops      []IOOp
	deadline time.Time
	done     chan error
}

type ctrlReq struct {
	fn          func(c *C.xds_client_t) error
	unregBufRef uint64 // non-zero for buffer unregister: may execute while unrelated bufRefs are in flight
	done        chan error
}

type inflightEntry struct {
	batch         *activeBatch
	expectedBytes uint64
	bufRef        uint64
	slices        []BufferSlice
}

func (e inflightEntry) usesBufRef(ref uint64) bool {
	if e.bufRef == ref {
		return true
	}
	for i := range e.slices {
		if e.slices[i].BufferRef == ref {
			return true
		}
	}
	return false
}

type activeBatch struct {
	req           *batchReq
	pending       int
	unsent        int
	inflight      int
	expiredUnsent bool
	firstErr      error
}

type queuedOp struct {
	batch *activeBatch
	op    IOOp
}

// opRing is an O(1) double-ended ring queue for pending dispatcher operations.
type opRing struct {
	buf  []queuedOp
	head int
	cnt  int
}

func (r *opRing) len() int { return r.cnt }

func (r *opRing) grow() {
	newCap := max(len(r.buf)*2, 64)
	nb := make([]queuedOp, newCap)
	if r.cnt > 0 {
		mask := len(r.buf) - 1
		first := min(len(r.buf)-(r.head&mask), r.cnt)
		copy(nb, r.buf[r.head&mask:(r.head&mask)+first])
		if first < r.cnt {
			copy(nb[first:], r.buf[:r.cnt-first])
		}
	}
	r.buf = nb
	r.head = 0
}

func (r *opRing) pushBack(q queuedOp) {
	if r.cnt == len(r.buf) {
		r.grow()
	}
	mask := len(r.buf) - 1
	r.buf[(r.head+r.cnt)&mask] = q
	r.cnt++
}

func (r *opRing) pushFront(q queuedOp) {
	if r.cnt == len(r.buf) {
		r.grow()
	}
	mask := len(r.buf) - 1
	r.head = (r.head - 1) & mask
	r.buf[r.head] = q
	r.cnt++
}

func (r *opRing) peekFront() queuedOp {
	return r.buf[r.head]
}

func (r *opRing) popFront() queuedOp {
	mask := len(r.buf) - 1
	q := r.buf[r.head]
	r.buf[r.head] = queuedOp{}
	r.head = (r.head + 1) & mask
	r.cnt--
	return q
}

const (
	defaultQueueDepth   = 64
	maxPumpBatch        = 64
	defaultTimeout      = 30 * time.Second
	defaultCloseTimeout = 6 * time.Second
	faultedCloseTimeout = 1 * time.Second
)

type pumpFunc func(
	submitOps []C.jfs_xds_io_op_t,
	slices []C.struct_xds_buffer_slice,
	resultBuf []C.struct_xds_client_result,
	waitUs uint32,
) int

// Client is a concurrency-safe Go wrapper around xds_client_t.
// Data-plane SHM ring access is owned exclusively by a single LockOSThread goroutine
// that pipelines concurrent callers up to QueueDepth and pumps submissions/completions
// in batches via a single CGO call.
type Client struct {
	raw            *C.xds_client_t
	meta           Metadata
	maxQD          int
	pumpFn         pumpFunc
	closeFn        func(raw *C.xds_client_t)
	abortFn        func()
	closeTimeout   time.Duration
	ctrlTimeout    time.Duration
	closeMu        sync.Mutex
	directInflight int
	directDoneCh   chan struct{}
	closeOnce      sync.Once
	closeErr       error
	closed         atomic.Bool
	rawLeaked      atomic.Bool
	closeTimedOut  atomic.Bool
	leakedDMA      atomic.Int32

	// Atomic submission gate: guarantees Close never orphans queued requests.
	inMu         sync.Mutex
	stopping     bool
	stopDeadline time.Time
	faultErr     error
	faultCh      chan struct{}
	faultOnce    sync.Once
	inReqs       []*batchReq
	inCtrls      []*ctrlReq
	notifyCh     chan struct{}
	doneCh       chan struct{}
	wakeFlag     C.uint32_t
}

// Connect opens a session to a running xds_service.
// Hardware backend selection is negotiated transparently by xds_client via the service HELLO reply.
func Connect(cfg Config) (*Client, error) {
	if cfg.ServiceName == "" {
		return nil, fmt.Errorf("xds: service name is required")
	}
	if cfg.WorldSize == 0 {
		cfg.WorldSize = 1
	}
	if cfg.QueueDepth <= 0 {
		cfg.QueueDepth = defaultQueueDepth
	}
	cfg.QueueDepth = min(cfg.QueueDepth, int(C.XDS_SHM_DEFAULT_REQUEST_CAPACITY))

	cname := C.CString(cfg.ServiceName)
	defer C.free(unsafe.Pointer(cname))

	reqCaps := CapCPUBufferAlloc
	if cfg.RequireDirect {
		reqCaps |= CapGPUDirect
	}
	opts := C.struct_xds_client_options{
		service_name:          cname,
		rank_id:               C.uint32_t(cfg.Rank),
		world_size:            C.uint32_t(cfg.WorldSize),
		required_capabilities: C.uint64_t(reqCaps),
	}

	connectTO := cfg.ConnectTimeout
	if connectTO <= 0 {
		connectTO = defaultTimeout
	}
	connectMs := max(connectTO.Milliseconds(), 1)

	var raw *C.xds_client_t
	if rc := C.xds_client_connect_timeout(&opts, C.uint32_t(connectMs), &raw); rc != 0 {
		return nil, xdsErr("connect", int(rc))
	}

	var cmeta C.struct_xds_client_metadata
	if rc := C.xds_client_get_metadata(raw, &cmeta); rc != 0 {
		C.xds_client_close(raw)
		return nil, xdsErr("get_metadata", int(rc))
	}

	c := &Client{
		raw:   raw,
		maxQD: cfg.QueueDepth,
		meta: Metadata{
			Capabilities:      uint64(cmeta.capabilities),
			BlobSizeBytes:     uint64(cmeta.blob_size_bytes),
			IOUnitSize:        uint64(cmeta.io_unit_size),
			CapacityBytes:     uint64(cmeta.capacity_bytes),
			GPUBufferSize:     uint64(cmeta.gpu_buffer_size_bytes),
			QueueID:           uint32(cmeta.queue_id),
			WorkerID:          uint32(cmeta.worker_id),
			ServiceGeneration: uint64(cmeta.service_generation),
		},
		faultCh:  make(chan struct{}),
		notifyCh: make(chan struct{}, 1),
		doneCh:   make(chan struct{}),
	}
	c.pumpFn = c.cgoPump
	c.closeFn = func(r *C.xds_client_t) { C.xds_client_close(r) }
	go c.runLoop()
	return c, nil
}

// Meta returns immutable service metadata negotiated during Connect.
func (c *Client) Meta() Metadata {
	return c.meta
}

// DirectEnabled reports whether the connected xds_service supports device P2P DMA.
func (c *Client) DirectEnabled() bool {
	return c.meta.Capabilities&CapGPUDirect != 0
}

// Faulted returns the fatal session error (such as an in-flight I/O timeout or SHM ring failure)
// if this client session has been poisoned, or nil if healthy.
func (c *Client) Faulted() error {
	c.inMu.Lock()
	err := c.faultErr
	c.inMu.Unlock()
	return err
}

// FaultCh returns a channel that is closed once the session enters a fatal fault state.
// Guaranteed to be closed before any timed-out/failed caller is notified.
func (c *Client) FaultCh() <-chan struct{} {
	return c.faultCh
}

// HasUncompletedDMA reports whether submitted DMA requests or stalled control RPCs remain
// unconfirmed on this session. While true, callers must quarantine referenced buffers instead
// of reusing or freeing them.
func (c *Client) HasUncompletedDMA() bool {
	return c.leakedDMA.Load() > 0 || c.rawLeaked.Load()
}

func (c *Client) effectiveCloseTimeout() time.Duration {
	if c.closeTimeout > 0 {
		return c.closeTimeout
	}
	if c.Faulted() != nil {
		return faultedCloseTimeout
	}
	return defaultCloseTimeout
}

func (c *Client) beginDirectCall() (*C.xds_client_t, error) {
	if err := c.Faulted(); err != nil {
		return nil, err
	}
	c.closeMu.Lock()
	defer c.closeMu.Unlock()
	if c.closed.Load() || c.rawLeaked.Load() {
		return nil, ErrClosed
	}
	c.directInflight++
	return c.raw, nil
}

func (c *Client) endDirectCall() {
	c.closeMu.Lock()
	c.directInflight--
	if c.directInflight == 0 && c.directDoneCh != nil {
		close(c.directDoneCh)
		c.directDoneCh = nil
	}
	c.closeMu.Unlock()
}

// AbortControl interrupts any blocked native control-socket RPC via xds_client_abort so
// stalled RegisterDeviceBuffer / AllocCPUBuffer / UnregisterDeviceBuffer calls unwind promptly.
func (c *Client) AbortControl() {
	c.closeMu.Lock()
	abortFn := c.abortFn
	if abortFn == nil && c.raw != nil {
		C.xds_client_abort(c.raw)
	}
	c.closeMu.Unlock()
	if abortFn != nil {
		abortFn()
	}
}

// Close atomically closes submission intake, drains or fails all accepted requests cleanly,
// stops the dispatcher loop, waits for active direct control calls, and disconnects from
// xds_service under one overall bounded timeout so a silent peer on the control socket cannot
// hang callers indefinitely or free c.raw while a blocked C callback still references it.
func (c *Client) Close() error {
	c.closeOnce.Do(func() {
		timeout := c.effectiveCloseTimeout()
		deadline := time.Now().Add(timeout)

		c.inMu.Lock()
		c.stopping = true
		c.stopDeadline = deadline
		c.closed.Store(true)
		c.inMu.Unlock()
		c.signalWake()

		failTimeout := func() {
			c.AbortControl()
			c.rawLeaked.Store(true)
			c.leakedDMA.Add(1)
			c.setFault(ErrTimeout)
			c.signalWake()
			c.closeErr = fmt.Errorf("xds close: %w", ErrTimeout)
		}

		// Phase 1: Wait for dispatcher loop to exit within the overall close budget.
		if rem := time.Until(deadline); rem <= 0 {
			select {
			case <-c.doneCh:
			default:
				failTimeout()
				return
			}
		} else {
			timer := time.NewTimer(rem)
			select {
			case <-c.doneCh:
				timer.Stop()
			case <-timer.C:
				failTimeout()
				return
			}
		}

		// Phase 2: Wait for active direct control calls (RegisterDeviceBuffer / AllocCPUBuffer)
		// to return before touching c.raw, aborting native control waits if any are still active.
		c.closeMu.Lock()
		if c.directInflight > 0 {
			ch := make(chan struct{})
			c.directDoneCh = ch
			c.closeMu.Unlock()
			c.AbortControl()
			rem := time.Until(deadline)
			if rem <= 0 {
				failTimeout()
				return
			}
			timer := time.NewTimer(rem)
			select {
			case <-ch:
				timer.Stop()
			case <-timer.C:
				failTimeout()
				return
			}
			c.closeMu.Lock()
		}
		if c.rawLeaked.Load() || c.directInflight > 0 {
			c.closeMu.Unlock()
			failTimeout()
			return
		}
		raw := c.raw
		c.raw = nil
		c.closeMu.Unlock()

		// Phase 3: Disconnect native xds_client_t within remaining budget.
		if raw != nil || c.closeFn != nil {
			fn := c.closeFn
			if fn == nil {
				fn = func(r *C.xds_client_t) { C.xds_client_close(r) }
			}
			done := make(chan struct{})
			go func() {
				fn(raw)
				close(done)
			}()
			rem := time.Until(deadline)
			if rem <= 0 {
				select {
				case <-done:
				default:
					failTimeout()
				}
				return
			}
			timer := time.NewTimer(rem)
			select {
			case <-done:
				timer.Stop()
			case <-timer.C:
				failTimeout()
			}
		}
		if c.closeErr == nil && c.closeTimedOut.Load() {
			c.closeErr = fmt.Errorf("xds close: %w", ErrTimeout)
		}
	})
	return c.closeErr
}

// RegisterDeviceBuffer pins caller-owned device memory (accelerator VRAM) through xDS.
// Executed directly on the caller's OS thread so accelerator runtime thread-local contexts
// remain intact; xds_client guards control_fd internally.
func (c *Client) RegisterDeviceBuffer(devPtr uintptr, size uint64) (uint64, error) {
	if devPtr == 0 || size == 0 {
		return 0, syscall.EINVAL
	}
	raw, err := c.beginDirectCall()
	if err != nil {
		return 0, err
	}
	defer c.endDirectCall()
	if raw == nil {
		return 0, ErrClosed
	}
	var ref C.uint64_t
	rc := C.jfs_xds_register_device_buffer(raw, C.uint64_t(devPtr), C.uint64_t(size), &ref)
	if rc != 0 {
		err = xdsErr("register_gpu_buffer", int(rc))
		c.faultIfControlDisconnected(err)
		return 0, err
	}
	return uint64(ref), nil
}

// UnregisterDeviceBuffer unregisters a previously registered device buffer.
// Fails if timed-out DMA remains unconfirmed on this session so callers cannot prematurely free VRAM.
func (c *Client) UnregisterDeviceBuffer(bufRef uint64) error {
	if c.HasUncompletedDMA() {
		if err := c.Faulted(); err != nil {
			return fmt.Errorf("%w: uncompleted DMA prevents buffer unregister", err)
		}
		return syscall.EBUSY
	}
	return c.execControlForBuf(bufRef, func(raw *C.xds_client_t) error {
		if rc := C.xds_client_unregister_buffer(raw, C.uint64_t(bufRef)); rc != 0 {
			return xdsErr("unregister_buffer", int(rc))
		}
		return nil
	})
}

// AllocCPUBuffer allocates a zero-copy shared hugepage CPU buffer from xds_service.
func (c *Client) AllocCPUBuffer(size uint64) (*CPUBuffer, error) {
	if size == 0 {
		return nil, syscall.EINVAL
	}
	raw, err := c.beginDirectCall()
	if err != nil {
		return nil, err
	}
	defer c.endDirectCall()
	if raw == nil {
		return nil, ErrClosed
	}
	var addr unsafe.Pointer
	var ref C.uint64_t
	if rc := C.xds_client_alloc_buffer(raw, C.uint64_t(size), &addr, &ref); rc != 0 {
		err = xdsErr("alloc_buffer", int(rc))
		c.faultIfControlDisconnected(err)
		return nil, err
	}
	return &CPUBuffer{
		Ref:  uint64(ref),
		Addr: addr,
		Data: unsafe.Slice((*byte)(addr), size),
	}, nil
}

// FreeCPUBuffer releases a shared CPU buffer previously allocated via AllocCPUBuffer.
func (c *Client) FreeCPUBuffer(buf *CPUBuffer) error {
	if buf == nil || buf.Ref == 0 {
		return nil
	}
	if c.HasUncompletedDMA() {
		if err := c.Faulted(); err != nil {
			return err
		}
		return syscall.EBUSY
	}
	ref := buf.Ref
	err := c.execControl(func(raw *C.xds_client_t) error {
		if rc := C.xds_client_free_buffer(raw, C.uint64_t(ref)); rc != 0 {
			return xdsErr("free_buffer", int(rc))
		}
		return nil
	})
	if err == nil {
		buf.Ref = 0
		buf.Addr = nil
		buf.Data = nil
	}
	return err
}

// GetBlob leases a pre-allocated NVMe blob handle owned by this client's queue.
func (c *Client) GetBlob(timeout time.Duration) (uintptr, error) {
	if timeout <= 0 {
		timeout = defaultTimeout
	}
	var handle uintptr
	err := c.execControl(func(raw *C.xds_client_t) error {
		var h C.uintptr_t
		if rc := C.xds_client_get_blob(raw, C.uint64_t(timeout.Microseconds()), &h); rc != 0 {
			return xdsErr("get_blob", int(rc))
		}
		handle = uintptr(h)
		return nil
	})
	return handle, err
}

// ReleaseBlob returns a leased blob handle back to xds_service.
func (c *Client) ReleaseBlob(handle uintptr) error {
	if handle == 0 {
		return nil
	}
	return c.execControl(func(raw *C.xds_client_t) error {
		if rc := C.xds_client_release_blob(raw, C.uintptr_t(handle)); rc != 0 {
			return xdsErr("release_blob", int(rc))
		}
		return nil
	})
}

func (c *Client) rejectErrLocked() error {
	if c.faultErr != nil {
		return c.faultErr
	}
	return ErrClosed
}

// ExecOps submits all ops asynchronously into the pipelined dispatcher and blocks until
// every submitted op has completed or the batch deadline expires.
// If an already-submitted op times out, the session enters fault state and uncompleted
// DMA is tracked via HasUncompletedDMA so callers do not reuse or free active buffers.
func (c *Client) ExecOps(ops []IOOp, timeout time.Duration) error {
	if len(ops) == 0 {
		return nil
	}
	if timeout <= 0 {
		timeout = defaultTimeout
	}
	req := &batchReq{
		ops:      ops,
		deadline: time.Now().Add(timeout),
		done:     make(chan error, 1),
	}
	c.inMu.Lock()
	if c.stopping || c.faultErr != nil {
		err := c.rejectErrLocked()
		c.inMu.Unlock()
		return err
	}
	c.inReqs = append(c.inReqs, req)
	c.inMu.Unlock()
	c.signalWake()
	return <-req.done
}

func (c *Client) execControl(fn func(raw *C.xds_client_t) error) error {
	return c.execControlForBuf(0, fn)
}

func (c *Client) execControlForBuf(unregBufRef uint64, fn func(raw *C.xds_client_t) error) error {
	req := &ctrlReq{
		fn:          fn,
		unregBufRef: unregBufRef,
		done:        make(chan error, 1),
	}
	c.inMu.Lock()
	if c.stopping || c.faultErr != nil {
		err := c.rejectErrLocked()
		c.inMu.Unlock()
		return err
	}
	c.inCtrls = append(c.inCtrls, req)
	c.inMu.Unlock()
	c.signalWake()
	return <-req.done
}

func (c *Client) signalWake() {
	atomic.StoreUint32((*uint32)(unsafe.Pointer(&c.wakeFlag)), 1)
	select {
	case c.notifyCh <- struct{}{}:
	default:
	}
}

func (c *Client) clearWake() {
	atomic.StoreUint32((*uint32)(unsafe.Pointer(&c.wakeFlag)), 0)
}

func (c *Client) setFault(err error) {
	c.inMu.Lock()
	if c.faultErr == nil {
		c.faultErr = err
	}
	c.inMu.Unlock()
	c.faultOnce.Do(func() {
		if c.faultCh != nil {
			close(c.faultCh)
		}
	})
}

// isSessionFatalControlErr reports control-socket errors indicating xds_service closed the
// session (e.g. daemon restart/crash), after which this client can no longer be reused.
func isSessionFatalControlErr(err error) bool {
	return errors.Is(err, syscall.ECONNRESET) ||
		errors.Is(err, syscall.EPIPE) ||
		errors.Is(err, syscall.ECONNABORTED) ||
		errors.Is(err, syscall.ESHUTDOWN)
}

func (c *Client) faultIfControlDisconnected(err error) {
	if isSessionFatalControlErr(err) {
		c.setFault(err)
		c.signalWake()
	}
}

// runLoop exclusively owns the data-plane SHM ring of c.raw on a pinned OS thread.
func (c *Client) runLoop() {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	defer close(c.doneCh)

	var (
		pending       opRing
		activeBatches []*activeBatch
		pendingCtrls  []*ctrlReq
		inflight      = make(map[uint64]inflightEntry, c.maxQD*2)
		leaked        = make(map[uint64]struct{})
		submitBuf     [maxPumpBatch]C.jfs_xds_io_op_t
		submitMeta    [maxPumpBatch]queuedOp
		resultBuf     [maxPumpBatch]C.struct_xds_client_result
		sliceBuf      []C.struct_xds_buffer_slice
		faultErr      error
		stopping      bool
	)

	finishBatch := func(b *activeBatch) {
		b.req.done <- b.firstErr
	}

	failAllPending := func(err error) {
		for pending.len() > 0 {
			q := pending.popFront()
			if q.batch.expiredUnsent {
				continue
			}
			q.batch.unsent--
			if q.batch.firstErr == nil {
				q.batch.firstErr = err
			}
			q.batch.pending--
			if q.batch.pending == 0 {
				finishBatch(q.batch)
			}
		}
		dst := 0
		for _, b := range activeBatches {
			if b.pending > 0 {
				activeBatches[dst] = b
				dst++
			}
		}
		activeBatches = activeBatches[:dst]
		for _, ctrl := range pendingCtrls {
			ctrl.done <- err
		}
		pendingCtrls = pendingCtrls[:0]
	}

	// enterFault enforces strict happens-before ordering:
	// 1) register all in-flight ops in leaked and publish c.leakedDMA + Faulted/FaultCh FIRST,
	// 2) only THEN wake any blocked caller via req.done so no woken caller can observe
	//    HasUncompletedDMA() == false and prematurely reuse/unpin active buffers.
	enterFault := func(err error) {
		var toNotify []*activeBatch
		for id, entry := range inflight {
			delete(inflight, id)
			leaked[id] = struct{}{}
			entry.batch.inflight--
			if entry.batch.firstErr == nil {
				entry.batch.firstErr = err
			}
			entry.batch.pending--
			if entry.batch.pending == 0 {
				toNotify = append(toNotify, entry.batch)
			}
		}
		c.leakedDMA.Store(int32(len(leaked)))
		if faultErr == nil {
			faultErr = err
			c.setFault(err)
		}
		for _, b := range toNotify {
			finishBatch(b)
		}
		failAllPending(faultErr)
	}

	var stopDeadline time.Time
	ingestIncoming := func() {
		// Drain newly arrived requests and shutdown/fault state atomically.
		c.inMu.Lock()
		stopping = c.stopping
		stopDeadline = c.stopDeadline
		extFault := c.faultErr
		reqs := c.inReqs
		c.inReqs = nil
		ctrls := c.inCtrls
		c.inCtrls = nil
		c.clearWake()
		c.inMu.Unlock()

		// If Close() or another path poisoned the session externally, transition via enterFault
		// so every in-flight ExecOps and queued control caller is woken instead of stranded.
		if faultErr == nil && extFault != nil {
			enterFault(extFault)
		}

		for _, req := range reqs {
			if faultErr != nil {
				req.done <- faultErr
				continue
			}
			if stopping {
				req.done <- ErrClosed
				continue
			}
			b := &activeBatch{
				req:     req,
				pending: len(req.ops),
				unsent:  len(req.ops),
			}
			activeBatches = append(activeBatches, b)
			for i := range req.ops {
				pending.pushBack(queuedOp{batch: b, op: req.ops[i]})
			}
		}
		for _, ctrl := range ctrls {
			if faultErr != nil {
				ctrl.done <- faultErr
				continue
			}
			if stopping {
				ctrl.done <- ErrClosed
				continue
			}
			pendingCtrls = append(pendingCtrls, ctrl)
		}

		if stopping {
			failAllPending(ErrClosed)
		}
	}

	expireQueuedBatches := func(now time.Time) time.Time {
		var earliest time.Time
		dst := 0
		for _, b := range activeBatches {
			if b.pending == 0 {
				continue
			}
			if b.inflight == 0 && b.unsent > 0 && !now.Before(b.req.deadline) {
				b.expiredUnsent = true
				if b.firstErr == nil {
					b.firstErr = ErrTimeout
				}
				b.pending -= b.unsent
				b.unsent = 0
				if b.pending == 0 {
					finishBatch(b)
					continue
				}
			}
			if b.unsent > 0 && (earliest.IsZero() || b.req.deadline.Before(earliest)) {
				earliest = b.req.deadline
			}
			activeBatches[dst] = b
			dst++
		}
		activeBatches = activeBatches[:dst]
		for pending.len() > 0 && pending.peekFront().batch.expiredUnsent {
			pending.popFront()
		}
		return earliest
	}

	for {
		ingestIncoming()

		// Execute queued control ops while pausing data-plane pumpFn (preventing concurrent
		// access to c.raw / client->readv_groups). Running ctrl.fn asynchronously under a
		// bounded wait guarantees a silent control socket cannot freeze in-flight ExecOps
		// deadline enforcement, purely queued request deadlines, or Client.Close().
		if faultErr == nil && !stopping && len(pendingCtrls) > 0 {
			ctrl := pendingCtrls[0]
			canRun := len(inflight) == 0
			if !canRun && ctrl.unregBufRef != 0 {
				canRun = true
				for _, entry := range inflight {
					if entry.usesBufRef(ctrl.unregBufRef) {
						canRun = false
						break
					}
				}
			}
			if canRun {
				pendingCtrls = pendingCtrls[1:]
				ctrlDone := make(chan error, 1)
				go func(fn func(*C.xds_client_t) error, raw *C.xds_client_t) {
					ctrlDone <- fn(raw)
				}(ctrl.fn, c.raw)

				ctrlTO := c.ctrlTimeout
				if ctrlTO <= 0 {
					ctrlTO = defaultTimeout
				}
				ctrlDeadline := time.Now().Add(ctrlTO)
				for _, b := range activeBatches {
					if b.inflight > 0 && b.req.deadline.Before(ctrlDeadline) {
						ctrlDeadline = b.req.deadline
					}
				}
				var stopDL time.Time
				for {
					prevStopping := stopping
					ingestIncoming()
					if stopping && !prevStopping {
						if !stopDeadline.IsZero() {
							stopDL = stopDeadline
						} else {
							stopDL = time.Now().Add(c.effectiveCloseTimeout())
						}
						c.AbortControl()
					}
					if faultErr != nil {
						c.AbortControl()
						c.rawLeaked.Store(true)
						ctrl.done <- faultErr
						break
					}

					now := time.Now()
					hardDL := ctrlDeadline
					if !stopDL.IsZero() && stopDL.Before(hardDL) {
						hardDL = stopDL
					}
					if !now.Before(hardDL) {
						// Stalled control RPC exceeded deadline: abort native control wait,
						// quarantine c.raw so Close() never frees it while C is blocked,
						// fault session, and unblock ctrl + all in-flight/queued ExecOps callers.
						c.AbortControl()
						c.rawLeaked.Store(true)
						enterFault(ErrTimeout)
						ctrl.done <- ErrTimeout
						break
					}

					waitDL := hardDL
					if queuedDL := expireQueuedBatches(now); !queuedDL.IsZero() && queuedDL.Before(waitDL) {
						waitDL = queuedDL
					}
					rem := waitDL.Sub(now)
					if rem <= 0 {
						continue
					}
					timer := time.NewTimer(rem)
					done := false
					select {
					case err := <-ctrlDone:
						timer.Stop()
						if isSessionFatalControlErr(err) {
							enterFault(err)
						}
						ctrl.done <- err
						done = true
					case <-c.notifyCh:
						timer.Stop()
					case <-timer.C:
					}
					if done {
						break
					}
				}
				continue
			}
		}

		// Enforce deadlines by scanning only activeBatches (typically len==1) instead of
		// iterating the full O(QD) inflight map on every pump turn, while preserving strict
		// separation between in-flight timeouts (session fault) and purely queued timeouts.
		// Sample time.Now() at most once per turn and reuse across submission & poll wait.
		var (
			now         time.Time
			minDeadline time.Time
		)
		if faultErr == nil && len(activeBatches) > 0 {
			now = time.Now()
			var inflightMin time.Time
			for _, b := range activeBatches {
				if b.inflight > 0 {
					dl := b.req.deadline
					if inflightMin.IsZero() || dl.Before(inflightMin) {
						inflightMin = dl
					}
				}
			}
			if stopping && !stopDeadline.IsZero() && !inflightMin.IsZero() && stopDeadline.Before(inflightMin) {
				inflightMin = stopDeadline
				if !now.Before(stopDeadline) {
					c.closeTimedOut.Store(true)
				}
			}
			if !inflightMin.IsZero() && !now.Before(inflightMin) {
				enterFault(ErrTimeout)
			} else {
				minDeadline = inflightMin
				if queuedDL := expireQueuedBatches(now); !queuedDL.IsZero() && (minDeadline.IsZero() || queuedDL.Before(minDeadline)) {
					minDeadline = queuedDL
				}
			}
		}

		// Idle / exit check under c.inMu so no concurrent arrival can be missed or orphaned.
		if pending.len() == 0 && len(inflight) == 0 && len(pendingCtrls) == 0 && (len(leaked) == 0 || stopping || c.rawLeaked.Load()) {
			c.inMu.Lock()
			if len(c.inReqs) > 0 || len(c.inCtrls) > 0 {
				c.inMu.Unlock()
				continue
			}
			if c.stopping {
				c.inMu.Unlock()
				return
			}
			c.clearWake()
			c.inMu.Unlock()
			<-c.notifyCh
			continue
		}

		// Prepare up to min(maxPumpBatch, maxQD - activeInflight, pending.len()) ops.
		nSub := 0
		if faultErr == nil && !stopping && len(pendingCtrls) == 0 && pending.len() > 0 {
			avail := min(c.maxQD-len(inflight)-len(leaked), maxPumpBatch)
			sliceBuf = sliceBuf[:0]
			if now.IsZero() {
				now = time.Now()
			}
			for pending.len() > 0 && nSub < avail {
				q := pending.popFront()
				if q.batch.expiredUnsent {
					continue
				}
				q.batch.unsent--
				if q.batch.firstErr == nil && !now.Before(q.batch.req.deadline) {
					// Expired before hitting SHM: fail only this batch without poisoning session.
					q.batch.firstErr = ErrTimeout
				}
				if q.batch.firstErr != nil {
					q.batch.pending--
					if q.batch.pending == 0 {
						finishBatch(q.batch)
					}
					continue
				}

				cop := C.jfs_xds_io_op_t{
					kind:          C.uint32_t(q.op.Kind),
					blob_handle:   C.uintptr_t(q.op.BlobHandle),
					buffer_ref:    C.uint64_t(q.op.BufferRef),
					buffer_offset: C.uint64_t(q.op.BufferOffset),
					blob_offset:   C.uint64_t(q.op.BlobOffset),
					size:          C.uint64_t(q.op.Size),
				}
				if q.op.Kind == OpReadV || q.op.Kind == OpWriteV {
					cop.slice_offset = C.uint32_t(len(sliceBuf))
					cop.slice_count = C.uint32_t(len(q.op.Slices))
					var total uint64
					for _, s := range q.op.Slices {
						sliceBuf = append(sliceBuf, C.struct_xds_buffer_slice{
							buffer_ref: C.uint64_t(s.BufferRef),
							offset:     C.uint64_t(s.Offset),
							length:     C.uint64_t(s.Length),
						})
						total += s.Length
					}
					cop.size = C.uint64_t(total)
				}
				submitBuf[nSub] = cop
				submitMeta[nSub] = q
				nSub++
			}
		}

		// Bound C poll spin duration by nearest in-flight or queued deadline so timeouts fire promptly.
		var waitUs uint32
		if nSub == 0 {
			if len(inflight) > 0 {
				waitUs = 200
				if !minDeadline.IsZero() {
					if now.IsZero() {
						now = time.Now()
					}
					rem := minDeadline.Sub(now)
					if rem <= 0 {
						waitUs = 0
					} else if us := rem.Microseconds(); us < int64(waitUs) {
						waitUs = uint32(max(us, 1))
					}
				}
			} else if len(leaked) > 0 {
				waitUs = 500
			}
		}

		nDone, retry := c.pumpOnce(submitBuf[:nSub], submitMeta[:nSub], sliceBuf, &resultBuf, inflight, leaked, finishBatch, waitUs)
		for _, q := range slices.Backward(retry) {
			q.batch.unsent++
			pending.pushFront(q)
		}
		if nDone < 0 {
			enterFault(xdsErr("poll_burst", nDone))
		}
	}
}

func (c *Client) cgoPump(
	submitOps []C.jfs_xds_io_op_t,
	slices []C.struct_xds_buffer_slice,
	resultBuf []C.struct_xds_client_result,
	waitUs uint32,
) int {
	var opsPtr *C.jfs_xds_io_op_t
	if len(submitOps) > 0 {
		opsPtr = &submitOps[0]
	}
	var slicesPtr *C.struct_xds_buffer_slice
	if len(slices) > 0 {
		slicesPtr = &slices[0]
	}
	var submitted C.uint32_t
	return int(C.jfs_xds_pump(
		c.raw,
		opsPtr,
		C.uint32_t(len(submitOps)),
		slicesPtr,
		&submitted,
		&resultBuf[0],
		C.uint32_t(len(resultBuf)),
		C.uint32_t(waitUs),
		&c.wakeFlag,
	))
}

func (c *Client) pumpOnce(
	submitOps []C.jfs_xds_io_op_t,
	submitMeta []queuedOp,
	slices []C.struct_xds_buffer_slice,
	resultBuf *[maxPumpBatch]C.struct_xds_client_result,
	inflight map[uint64]inflightEntry,
	leaked map[uint64]struct{},
	finishBatch func(*activeBatch),
	waitUs uint32,
) (int, []queuedOp) {
	nDone := c.pumpFn(submitOps, slices, resultBuf[:], waitUs)

	var retry []queuedOp
	for i := range submitOps {
		rc := int(submitOps[i].submit_rc)
		q := submitMeta[i]
		if rc == 0 {
			reqID := uint64(submitOps[i].request_id)
			inflight[reqID] = inflightEntry{
				batch:         q.batch,
				expectedBytes: uint64(submitOps[i].size),
				bufRef:        q.op.BufferRef,
				slices:        q.op.Slices,
			}
			q.batch.inflight++
			continue
		}
		if rc == -int(syscall.EAGAIN) || rc == -int(syscall.ENOSPC) {
			retry = submitMeta[i:]
			break
		}
		if q.batch.firstErr == nil {
			q.batch.firstErr = xdsErr("submit", rc)
		}
		q.batch.pending--
		if q.batch.pending == 0 {
			finishBatch(q.batch)
		}
	}

	if nDone > 0 {
		for i := range nDone {
			res := resultBuf[i]
			reqID := uint64(res.request_id)
			if _, wasLeaked := leaked[reqID]; wasLeaked {
				delete(leaked, reqID)
				c.leakedDMA.Store(int32(len(leaked)))
				continue
			}
			entry, ok := inflight[reqID]
			if !ok {
				continue
			}
			delete(inflight, reqID)
			entry.batch.inflight--

			if res.status != 0 {
				if entry.batch.firstErr == nil {
					entry.batch.firstErr = xdsErr("io_complete", int(res.status))
				}
			} else if uint64(res.completed_bytes) != entry.expectedBytes {
				if entry.batch.firstErr == nil {
					entry.batch.firstErr = fmt.Errorf("xds: short io: got %d bytes, want %d",
						uint64(res.completed_bytes), entry.expectedBytes)
				}
			}
			entry.batch.pending--
			if entry.batch.pending == 0 {
				finishBatch(entry.batch)
			}
		}
	}
	return nDone, retry
}

func xdsErr(op string, rc int) error {
	if rc == 0 {
		return nil
	}
	eno := syscall.Errno(-rc)
	if rc > 0 {
		eno = syscall.Errno(rc)
	}
	return fmt.Errorf("xds %s: %w", op, eno)
}

// testPumpOp and testPumpResult mirror the C batch structs for pure-Go dispatcher unit tests.
type testPumpOp struct {
	Kind       OpKind
	BlobOffset uint64
	Size       uint64
	SubmitRC   int
	RequestID  uint64
}

type testPumpResult struct {
	RequestID      uint64
	Status         int32
	CompletedBytes uint64
}

func newTestDispatcherClient(qd int, fn func(ops []testPumpOp, results []testPumpResult, waitUs uint32) int) *Client {
	c := &Client{
		maxQD:    qd,
		faultCh:  make(chan struct{}),
		notifyCh: make(chan struct{}, 1),
		doneCh:   make(chan struct{}),
	}
	c.pumpFn = func(submitOps []C.jfs_xds_io_op_t, _ []C.struct_xds_buffer_slice, resultBuf []C.struct_xds_client_result, waitUs uint32) int {
		goOps := make([]testPumpOp, len(submitOps))
		for i, op := range submitOps {
			goOps[i] = testPumpOp{
				Kind:       OpKind(op.kind),
				BlobOffset: uint64(op.blob_offset),
				Size:       uint64(op.size),
			}
		}
		goRes := make([]testPumpResult, len(resultBuf))
		n := fn(goOps, goRes, waitUs)
		for i := range goOps {
			submitOps[i].submit_rc = C.int32_t(goOps[i].SubmitRC)
			submitOps[i].request_id = C.uint64_t(goOps[i].RequestID)
		}
		if n > 0 {
			for i := range min(n, len(resultBuf)) {
				resultBuf[i].request_id = C.uint64_t(goRes[i].RequestID)
				resultBuf[i].status = C.int32_t(goRes[i].Status)
				resultBuf[i].completed_bytes = C.uint64_t(goRes[i].CompletedBytes)
			}
		}
		return n
	}
	go c.runLoop()
	return c
}

func (c *Client) execControlForTest(fn func() error) error {
	return c.execControl(func(_ *C.xds_client_t) error { return fn() })
}

func (c *Client) execControlForBufTest(bufRef uint64, fn func() error) error {
	return c.execControlForBuf(bufRef, func(_ *C.xds_client_t) error { return fn() })
}

func (c *Client) execDirectCallForTest(fn func() error) error {
	if _, err := c.beginDirectCall(); err != nil {
		return err
	}
	defer c.endDirectCall()
	err := fn()
	c.faultIfControlDisconnected(err)
	return err
}

func (c *Client) setTestCloseHook(timeout time.Duration, fn func()) {
	c.closeTimeout = timeout
	c.closeFn = func(_ *C.xds_client_t) { fn() }
}
