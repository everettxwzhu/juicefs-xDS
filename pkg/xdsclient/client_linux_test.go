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

import (
	"errors"
	"fmt"
	"os"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
)

// TestDispatcherTimeoutAndSessionFault verifies P1-3:
// 1. ExecOps enforces its deadline promptly (5 ms timeout fails well before a 45 ms delayed completion).
// 2. An in-flight timeout poisons the session (Faulted != nil) and tracks HasUncompletedDMA until late completion drains.
// 3. UnregisterDeviceBuffer refuses to succeed while timed-out DMA remains unconfirmed.
func TestDispatcherTimeoutAndSessionFault(t *testing.T) {
	var (
		mu          sync.Mutex
		nextID      uint64
		submittedID uint64
		releaseCh   = make(chan struct{})
		released    atomic.Bool
	)

	pump := func(submitOps []testPumpOp, results []testPumpResult, waitUs uint32) int {
		mu.Lock()
		for i := range submitOps {
			nextID++
			submitOps[i].SubmitRC = 0
			submitOps[i].RequestID = nextID
			submittedID = nextID
		}
		id := submittedID
		mu.Unlock()

		if released.Load() && id != 0 {
			mu.Lock()
			if submittedID != 0 {
				results[0] = testPumpResult{
					RequestID:      submittedID,
					Status:         0,
					CompletedBytes: 4096,
				}
				submittedID = 0
				mu.Unlock()
				return 1
			}
			mu.Unlock()
		}
		if waitUs > 0 {
			select {
			case <-releaseCh:
			case <-time.After(time.Duration(waitUs) * time.Microsecond):
			}
		}
		return 0
	}

	c := newTestDispatcherClient(16, pump)
	defer c.Close()

	go func() {
		time.Sleep(45 * time.Millisecond)
		released.Store(true)
		close(releaseCh)
	}()

	start := time.Now()
	err := c.ExecOps([]IOOp{{Kind: OpRead, BlobHandle: 1, BufferRef: 1, Size: 4096}}, 5*time.Millisecond)
	elapsed := time.Since(start)
	if !errors.Is(err, ErrTimeout) {
		t.Fatalf("expected ErrTimeout, got %v (elapsed=%v)", err, elapsed)
	}
	if elapsed >= 35*time.Millisecond {
		t.Fatalf("timeout fired too late: %v (expected < 35ms)", elapsed)
	}
	if c.Faulted() == nil {
		t.Fatal("expected session to enter Faulted state after in-flight timeout")
	}
	if !c.HasUncompletedDMA() {
		t.Fatal("expected HasUncompletedDMA() == true before late completion arrives")
	}
	if uerr := c.UnregisterDeviceBuffer(1); uerr == nil {
		t.Fatal("expected UnregisterDeviceBuffer to fail while uncompleted DMA is outstanding")
	}
	if err2 := c.ExecOps([]IOOp{{Kind: OpRead, BlobHandle: 1, BufferRef: 1, Size: 4096}}, time.Second); err2 == nil {
		t.Fatal("expected subsequent ExecOps on faulted session to fail")
	}

	// Once the late completion arrives, background drain should clear HasUncompletedDMA.
	deadline := time.Now().Add(500 * time.Millisecond)
	for c.HasUncompletedDMA() && time.Now().Before(deadline) {
		time.Sleep(2 * time.Millisecond)
	}
	if c.HasUncompletedDMA() {
		t.Fatal("expected HasUncompletedDMA() to clear after late completion arrived")
	}
}

// TestDispatcherCloseNeverOrphansRequests verifies P1-4:
// Concurrent ExecOps, execControl, and duplicate Close calls across 128 iterations
// must never hang or abandon any accepted request.
func TestDispatcherCloseNeverOrphansRequests(t *testing.T) {
	for iter := range 128 {
		var (
			mu     sync.Mutex
			nextID uint64
			ready  []testPumpResult
		)
		pump := func(submitOps []testPumpOp, results []testPumpResult, waitUs uint32) int {
			mu.Lock()
			for i := range submitOps {
				nextID++
				submitOps[i].SubmitRC = 0
				submitOps[i].RequestID = nextID
				ready = append(ready, testPumpResult{
					RequestID:      nextID,
					Status:         0,
					CompletedBytes: submitOps[i].Size,
				})
			}
			n := min(len(ready), len(results))
			copy(results[:n], ready[:n])
			ready = ready[n:]
			mu.Unlock()
			if n == 0 && waitUs > 0 {
				time.Sleep(time.Duration(waitUs) * time.Microsecond)
			}
			return n
		}

		c := newTestDispatcherClient(16, pump)
		var wg sync.WaitGroup
		const callers = 6
		startCh := make(chan struct{})
		for idx := range callers {
			wg.Go(func() {
				<-startCh
				if idx%3 == 0 {
					err := c.execControlForTest(func() error { return nil })
					if err != nil && !errors.Is(err, ErrClosed) {
						t.Errorf("iter %d ctrl unexpected err: %v", iter, err)
					}
					return
				}
				err := c.ExecOps([]IOOp{{Kind: OpRead, BlobHandle: 1, BufferRef: 1, Size: 4096}}, time.Second)
				if err != nil && !errors.Is(err, ErrClosed) {
					t.Errorf("iter %d exec unexpected err: %v", iter, err)
				}
			})
		}
		for range 2 {
			wg.Go(func() {
				<-startCh
				_ = c.Close()
			})
		}
		close(startCh)

		done := make(chan struct{})
		go func() {
			wg.Wait()
			close(done)
		}()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			t.Fatalf("iter %d: Close orphaned a queued request (deadlock)", iter)
		}
	}
}

// TestDispatcherCloseWithStalledInflight verifies Close never hangs forever when the service
// stalls on an already-submitted op; deadline expiry breaks the stall cleanly.
func TestDispatcherCloseWithStalledInflight(t *testing.T) {
	var nextID atomic.Uint64
	submittedCh := make(chan struct{}, 1)
	pump := func(submitOps []testPumpOp, _ []testPumpResult, waitUs uint32) int {
		for i := range submitOps {
			id := nextID.Add(1)
			submitOps[i].SubmitRC = 0
			submitOps[i].RequestID = id
			select {
			case submittedCh <- struct{}{}:
			default:
			}
		}
		if waitUs > 0 {
			time.Sleep(time.Duration(waitUs) * time.Microsecond)
		}
		return 0
	}

	c := newTestDispatcherClient(8, pump)
	errCh := make(chan error, 1)
	go func() {
		errCh <- c.ExecOps([]IOOp{{Kind: OpRead, BlobHandle: 1, BufferRef: 1, Size: 4096}}, 20*time.Millisecond)
	}()
	<-submittedCh

	closeDone := make(chan struct{})
	go func() {
		_ = c.Close()
		close(closeDone)
	}()

	select {
	case err := <-errCh:
		if !errors.Is(err, ErrTimeout) {
			t.Fatalf("expected ErrTimeout, got %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("ExecOps hung on stalled inflight during Close")
	}
	select {
	case <-closeDone:
	case <-time.After(2 * time.Second):
		t.Fatal("Close hung on stalled inflight")
	}
}

// TestDispatcherRingQueueAndRetryOrder verifies O(1) opRing handles large batches and -EAGAIN retries cleanly.
func TestDispatcherRingQueueAndRetryOrder(t *testing.T) {
	var (
		mu       sync.Mutex
		nextID   uint64
		ready    []testPumpResult
		seenOffs []uint64
	)
	pump := func(submitOps []testPumpOp, results []testPumpResult, _ uint32) int {
		mu.Lock()
		defer mu.Unlock()
		for i := range submitOps {
			if i == 4 {
				submitOps[i].SubmitRC = -int(syscall.EAGAIN)
				break
			}
			nextID++
			submitOps[i].SubmitRC = 0
			submitOps[i].RequestID = nextID
			seenOffs = append(seenOffs, submitOps[i].BlobOffset)
			ready = append(ready, testPumpResult{
				RequestID:      nextID,
				Status:         0,
				CompletedBytes: submitOps[i].Size,
			})
		}
		n := min(len(ready), len(results))
		copy(results[:n], ready[:n])
		ready = ready[n:]
		return n
	}

	c := newTestDispatcherClient(32, pump)
	defer c.Close()

	const total = 512
	ops := make([]IOOp, total)
	for i := range total {
		ops[i] = IOOp{Kind: OpRead, BlobHandle: 1, BlobOffset: uint64(i) * 4096, BufferRef: 1, Size: 4096}
	}
	if err := c.ExecOps(ops, 5*time.Second); err != nil {
		t.Fatalf("ExecOps large batch failed: %v", err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(seenOffs) != total {
		t.Fatalf("submitted %d ops, want %d", len(seenOffs), total)
	}
	for i, off := range seenOffs {
		if off != uint64(i)*4096 {
			t.Fatalf("op %d out of order: got offset %d, want %d", i, off, uint64(i)*4096)
		}
	}
}

// TestDispatcherFaultPublishesLeakedDMABeforeNotify reproduces P1-1:
// With 1024 concurrent in-flight requests timing out simultaneously, EVERY woken caller MUST
// observe HasUncompletedDMA() == true, Faulted() != nil, and FaultCh() already closed.
func TestDispatcherFaultPublishesLeakedDMABeforeNotify(t *testing.T) {
	const total = 1024
	var submitted atomic.Int64
	allQueued := make(chan struct{})
	var once sync.Once
	pump := func(submitOps []testPumpOp, _ []testPumpResult, waitUs uint32) int {
		for i := range submitOps {
			id := uint64(submitted.Add(1))
			submitOps[i].SubmitRC = 0
			submitOps[i].RequestID = id
			if id == total-1 {
				once.Do(func() { close(allQueued) })
			}
		}
		if waitUs > 0 {
			time.Sleep(time.Duration(waitUs) * time.Microsecond)
		}
		return 0
	}

	c := newTestDispatcherClient(total, pump)
	defer c.Close()

	var (
		wg         sync.WaitGroup
		violations atomic.Int64
	)
	check := func(timeout time.Duration) {
		err := c.ExecOps([]IOOp{{Kind: OpRead, BlobHandle: 1, BufferRef: 1, Size: 4096}}, timeout)
		if !errors.Is(err, ErrTimeout) {
			t.Errorf("expected ErrTimeout, got %v", err)
			return
		}
		// Must ALREADY see leakedDMA, Faulted, and closed FaultCh upon wakeup!
		if !c.HasUncompletedDMA() || c.Faulted() == nil {
			violations.Add(1)
			return
		}
		select {
		case <-c.FaultCh():
		default:
			violations.Add(1)
		}
	}

	// First land 1023 ops into inflight deterministically, then trigger fault via op #1024's 5 ms deadline.
	for range total - 1 {
		wg.Go(func() { check(5 * time.Second) })
	}
	<-allQueued
	wg.Go(func() { check(5 * time.Millisecond) })

	wg.Wait()
	if got := submitted.Load(); got != total {
		t.Fatalf("expected all %d ops in inflight, got %d", total, got)
	}
	if v := violations.Load(); v != 0 {
		t.Fatalf("P1-1 ordering violation: %d/%d woken callers observed unpublished fault/quarantine state", v, total)
	}
}

// TestDispatcherPendingDeadlineIndependentOfInflight reproduces P2-5:
// With QD=1 occupied by an 80 ms op, a queued pending op with a 5 ms deadline must fail with
// ErrTimeout promptly (~5 ms) without waiting for the 80 ms op AND without poisoning the session.
func TestDispatcherPendingDeadlineIndependentOfInflight(t *testing.T) {
	var (
		mu          sync.Mutex
		nextID      uint64
		inflightID  uint64
		inflightSz  uint64
		submittedCh = make(chan struct{}, 1)
		releaseCh   = make(chan struct{})
		released    atomic.Bool
	)
	pump := func(submitOps []testPumpOp, results []testPumpResult, waitUs uint32) int {
		mu.Lock()
		for i := range submitOps {
			nextID++
			submitOps[i].SubmitRC = 0
			submitOps[i].RequestID = nextID
			inflightID = nextID
			inflightSz = submitOps[i].Size
			select {
			case submittedCh <- struct{}{}:
			default:
			}
		}
		if released.Load() && inflightID != 0 {
			results[0] = testPumpResult{
				RequestID:      inflightID,
				Status:         0,
				CompletedBytes: inflightSz,
			}
			inflightID = 0
			mu.Unlock()
			return 1
		}
		mu.Unlock()
		if waitUs > 0 {
			select {
			case <-releaseCh:
			case <-time.After(time.Duration(waitUs) * time.Microsecond):
			}
		}
		return 0
	}

	c := newTestDispatcherClient(1, pump)
	defer c.Close()

	longDone := make(chan error, 1)
	go func() {
		longDone <- c.ExecOps([]IOOp{{Kind: OpRead, BlobHandle: 1, BufferRef: 1, Size: 4096}}, 5*time.Second)
	}()
	<-submittedCh

	// Complete the long in-flight op after 80 ms.
	go func() {
		time.Sleep(80 * time.Millisecond)
		released.Store(true)
		close(releaseCh)
	}()

	// Submit a short-timeout op while QD=1 is completely occupied.
	start := time.Now()
	shortErr := c.ExecOps([]IOOp{{Kind: OpRead, BlobHandle: 1, BufferRef: 2, Size: 4096}}, 5*time.Millisecond)
	elapsed := time.Since(start)

	if !errors.Is(shortErr, ErrTimeout) {
		t.Fatalf("expected queued short op to return ErrTimeout, got %v", shortErr)
	}
	if elapsed >= 45*time.Millisecond {
		t.Fatalf("queued short op waited for long inflight op: elapsed=%v (want < 45ms)", elapsed)
	}
	if c.Faulted() != nil {
		t.Fatalf("purely queued timeout must NOT poison session, got Faulted=%v", c.Faulted())
	}

	// Long in-flight op must still finish cleanly with nil!
	if err := <-longDone; err != nil {
		t.Fatalf("long inflight op failed after queued sibling timed out: %v", err)
	}
}

// TestDispatcherCloseBoundedWhenNativeCloseHangs reproduces P2-6:
// If native xds_client_close blocks indefinitely on a silent peer socket, Client.Close()
// must return ErrTimeout within closeTimeout and preserve DMA quarantine.
func TestDispatcherCloseBoundedWhenNativeCloseHangs(t *testing.T) {
	c := newTestDispatcherClient(8, func(_ []testPumpOp, _ []testPumpResult, _ uint32) int { return 0 })
	unblockNative := make(chan struct{})
	defer close(unblockNative)
	c.setTestCloseHook(30*time.Millisecond, func() {
		<-unblockNative
	})

	start := time.Now()
	err := c.Close()
	elapsed := time.Since(start)
	if !errors.Is(err, ErrTimeout) {
		t.Fatalf("expected ErrTimeout on hung native close, got %v", err)
	}
	if elapsed > 500*time.Millisecond {
		t.Fatalf("bounded Close took too long: %v", elapsed)
	}
	if !c.HasUncompletedDMA() || c.Faulted() == nil {
		t.Fatalf("expected hung native close to mark faulted and keep quarantine active")
	}
}

func TestDispatcherUnregisterBypassesUnrelatedInflight(t *testing.T) {
	var (
		mu          sync.Mutex
		nextID      uint64
		inflightID  uint64
		inflightSz  uint64
		submittedCh = make(chan struct{}, 1)
		releaseCh   = make(chan struct{})
		released    atomic.Bool
	)
	pump := func(submitOps []testPumpOp, results []testPumpResult, waitUs uint32) int {
		mu.Lock()
		for i := range submitOps {
			nextID++
			submitOps[i].SubmitRC = 0
			submitOps[i].RequestID = nextID
			inflightID = nextID
			inflightSz = submitOps[i].Size
			select {
			case submittedCh <- struct{}{}:
			default:
			}
		}
		if released.Load() && inflightID != 0 {
			results[0] = testPumpResult{
				RequestID:      inflightID,
				Status:         0,
				CompletedBytes: inflightSz,
			}
			inflightID = 0
			mu.Unlock()
			return 1
		}
		mu.Unlock()
		if waitUs > 0 {
			select {
			case <-releaseCh:
			case <-time.After(time.Duration(waitUs) * time.Microsecond):
			}
		}
		return 0
	}

	c := newTestDispatcherClient(4, pump)
	defer c.Close()

	longDone := make(chan error, 1)
	go func() {
		longDone <- c.ExecOps([]IOOp{{Kind: OpRead, BlobHandle: 1, BufferRef: 1, Size: 4096}}, 5*time.Second)
	}()
	<-submittedCh

	// Unregistering unrelated bufRef=2 must execute immediately without waiting for bufRef=1.
	t0 := time.Now()
	if err := c.execControlForBufTest(2, func() error { return nil }); err != nil {
		t.Fatalf("unrelated unregister failed: %v", err)
	}
	if d := time.Since(t0); d > 40*time.Millisecond {
		t.Fatalf("unrelated bufRef=2 unregister stalled behind bufRef=1: %v", d)
	}

	// Unregistering in-flight bufRef=1 MUST wait until bufRef=1 completes.
	sameUnregDone := make(chan error, 1)
	go func() {
		sameUnregDone <- c.execControlForBufTest(1, func() error { return nil })
	}()
	select {
	case err := <-sameUnregDone:
		t.Fatalf("in-flight bufRef=1 unregistered prematurely: err=%v", err)
	case <-time.After(25 * time.Millisecond):
	}

	released.Store(true)
	close(releaseCh)
	if err := <-longDone; err != nil {
		t.Fatalf("long op failed: %v", err)
	}
	if err := <-sameUnregDone; err != nil {
		t.Fatalf("bufRef=1 unregister after completion failed: %v", err)
	}
}

// TestDispatcherHungControlDoesNotHangCloseOrIO reproduces P1 #3:
// A stalled control-socket RPC must not block Client.Close() past closeTimeout or wedge
// concurrent in-flight ExecOps deadline enforcement, and Close must never invoke native
// xds_client_close while a stalled C callback still references raw client state.
func TestDispatcherHungControlDoesNotHangCloseOrIO(t *testing.T) {
	t.Run("hung_ctrl_bounded_close", func(t *testing.T) {
		c := newTestDispatcherClient(4, func(_ []testPumpOp, _ []testPumpResult, _ uint32) int { return 0 })
		ctrlStarted := make(chan struct{})
		unblockCtrl := make(chan struct{})
		defer close(unblockCtrl)

		var closeCalled atomic.Bool
		c.setTestCloseHook(20*time.Millisecond, func() {
			closeCalled.Store(true)
		})

		ctrlDone := make(chan error, 1)
		go func() {
			ctrlDone <- c.execControlForBufTest(9, func() error {
				close(ctrlStarted)
				<-unblockCtrl
				return nil
			})
		}()
		<-ctrlStarted

		start := time.Now()
		err := c.Close()
		elapsed := time.Since(start)
		if !errors.Is(err, ErrTimeout) {
			t.Fatalf("expected ErrTimeout from Close during hung ctrl, got %v", err)
		}
		if elapsed > 150*time.Millisecond {
			t.Fatalf("Close hung past closeTimeout while ctrl was stalled: elapsed=%v", elapsed)
		}
		if closeCalled.Load() {
			t.Fatal("Close invoked native closeFn while stalled ctrl callback still owned raw client")
		}
		if !c.HasUncompletedDMA() || c.Faulted() == nil {
			t.Fatal("expected stalled ctrl Close timeout to fault session and retain DMA quarantine")
		}
		select {
		case cerr := <-ctrlDone:
			if !errors.Is(cerr, ErrTimeout) {
				t.Fatalf("expected stalled ctrl caller to receive ErrTimeout, got %v", cerr)
			}
		case <-time.After(100 * time.Millisecond):
			t.Fatal("stalled ctrl caller was not woken on Close timeout")
		}
	})

	t.Run("hung_ctrl_does_not_wedge_inflight_io_deadline", func(t *testing.T) {
		var (
			mu          sync.Mutex
			nextID      uint64
			submittedCh = make(chan struct{}, 1)
		)
		pump := func(submitOps []testPumpOp, _ []testPumpResult, waitUs uint32) int {
			mu.Lock()
			for i := range submitOps {
				nextID++
				submitOps[i].SubmitRC = 0
				submitOps[i].RequestID = nextID
				select {
				case submittedCh <- struct{}{}:
				default:
				}
			}
			mu.Unlock()
			if waitUs > 0 {
				time.Sleep(time.Duration(waitUs) * time.Microsecond)
			}
			return 0
		}
		c := newTestDispatcherClient(4, pump)
		c.setTestCloseHook(20*time.Millisecond, func() {})
		defer c.Close()

		ioDone := make(chan error, 1)
		go func() {
			ioDone <- c.ExecOps([]IOOp{{Kind: OpRead, BlobHandle: 1, BufferRef: 1, Size: 4096}}, 40*time.Millisecond)
		}()
		<-submittedCh

		ctrlStarted := make(chan struct{})
		unblockCtrl := make(chan struct{})
		defer close(unblockCtrl)
		ctrlDone := make(chan error, 1)
		go func() {
			ctrlDone <- c.execControlForBufTest(2, func() error {
				close(ctrlStarted)
				<-unblockCtrl
				return nil
			})
		}()
		<-ctrlStarted

		select {
		case err := <-ioDone:
			if !errors.Is(err, ErrTimeout) {
				t.Fatalf("expected in-flight ExecOps to fail with ErrTimeout, got %v", err)
			}
		case <-time.After(300 * time.Millisecond):
			t.Fatal("in-flight ExecOps deadline wedged behind stalled control callback")
		}
		select {
		case err := <-ctrlDone:
			if !errors.Is(err, ErrTimeout) {
				t.Fatalf("expected stalled ctrl to receive ErrTimeout, got %v", err)
			}
		case <-time.After(150 * time.Millisecond):
			t.Fatal("stalled ctrl caller did not fail with ErrTimeout")
		}
	})

	t.Run("hung_direct_call_bounded_close", func(t *testing.T) {
		c := newTestDispatcherClient(4, func(_ []testPumpOp, _ []testPumpResult, _ uint32) int { return 0 })
		directStarted := make(chan struct{})
		unblockDirect := make(chan struct{})
		defer close(unblockDirect)

		var closeCalled atomic.Bool
		c.setTestCloseHook(20*time.Millisecond, func() {
			closeCalled.Store(true)
		})

		go func() {
			_ = c.execDirectCallForTest(func() error {
				close(directStarted)
				<-unblockDirect
				return nil
			})
		}()
		<-directStarted

		start := time.Now()
		err := c.Close()
		elapsed := time.Since(start)
		if !errors.Is(err, ErrTimeout) {
			t.Fatalf("expected ErrTimeout from Close during hung direct call, got %v", err)
		}
		if elapsed > 150*time.Millisecond {
			t.Fatalf("Close hung past closeTimeout while direct call was stalled: elapsed=%v", elapsed)
		}
		if closeCalled.Load() {
			t.Fatal("Close invoked native closeFn while direct call still held raw client")
		}
		if !c.HasUncompletedDMA() || c.Faulted() == nil {
			t.Fatal("expected stalled direct call Close timeout to fault session and retain quarantine")
		}
	})

	t.Run("close_timeout_wakes_inflight_execops", func(t *testing.T) {
		var (
			mu          sync.Mutex
			nextID      uint64
			submittedCh = make(chan struct{}, 1)
		)
		pump := func(submitOps []testPumpOp, _ []testPumpResult, waitUs uint32) int {
			mu.Lock()
			for i := range submitOps {
				nextID++
				submitOps[i].SubmitRC = 0
				submitOps[i].RequestID = nextID
				select {
				case submittedCh <- struct{}{}:
				default:
				}
			}
			mu.Unlock()
			if waitUs > 0 {
				time.Sleep(time.Duration(waitUs) * time.Microsecond)
			}
			return 0
		}
		c := newTestDispatcherClient(4, pump)
		c.setTestCloseHook(15*time.Millisecond, func() {})

		ioDone := make(chan error, 1)
		go func() {
			// I/O timeout (500ms) > closeTimeout (15ms), matching default 30s vs 6s ratio.
			ioDone <- c.ExecOps([]IOOp{{Kind: OpRead, BlobHandle: 1, BufferRef: 1, Size: 4096}}, 500*time.Millisecond)
		}()
		<-submittedCh

		err := c.Close()
		if !errors.Is(err, ErrTimeout) {
			t.Fatalf("expected Close to return ErrTimeout, got %v", err)
		}
		select {
		case ioErr := <-ioDone:
			if !errors.Is(ioErr, ErrTimeout) {
				t.Fatalf("expected in-flight ExecOps to wake with ErrTimeout after Close timeout, got %v", ioErr)
			}
		case <-time.After(150 * time.Millisecond):
			t.Fatal("in-flight ExecOps remained hung after Close timed out")
		}
	})

	// P2 #3 regression: while a control RPC is blocked, newly submitted purely-queued ExecOps
	// must still honor their own deadline promptly without faulting the healthy session.
	t.Run("queued_execops_times_out_while_control_blocks", func(t *testing.T) {
		var (
			mu     sync.Mutex
			nextID uint64
		)
		pump := func(submitOps []testPumpOp, results []testPumpResult, waitUs uint32) int {
			mu.Lock()
			n := 0
			for i := range submitOps {
				nextID++
				submitOps[i].SubmitRC = 0
				submitOps[i].RequestID = nextID
				results[n] = testPumpResult{RequestID: nextID, Status: 0, CompletedBytes: submitOps[i].Size}
				n++
			}
			mu.Unlock()
			if n == 0 && waitUs > 0 {
				time.Sleep(time.Duration(waitUs) * time.Microsecond)
			}
			return n
		}
		c := newTestDispatcherClient(4, pump)
		defer c.Close()
		c.ctrlTimeout = 500 * time.Millisecond

		ctrlStarted := make(chan struct{})
		releaseCtrl := make(chan struct{})
		ctrlDone := make(chan error, 1)
		go func() {
			ctrlDone <- c.execControlForBufTest(0, func() error {
				close(ctrlStarted)
				<-releaseCtrl
				return nil
			})
		}()
		<-ctrlStarted

		start := time.Now()
		err := c.ExecOps([]IOOp{{Kind: OpRead, BlobHandle: 1, BufferRef: 1, Size: 4096}}, 15*time.Millisecond)
		elapsed := time.Since(start)
		if !errors.Is(err, ErrTimeout) {
			t.Fatalf("expected ErrTimeout for queued ExecOps during blocked control, got %v", err)
		}
		if elapsed > 80*time.Millisecond {
			t.Fatalf("queued ExecOps waited for blocked control instead of honoring 15ms deadline: elapsed=%v", elapsed)
		}
		if c.Faulted() != nil || c.HasUncompletedDMA() {
			t.Fatalf("purely queued timeout must NOT fault session or mark leaked DMA (fault=%v leaked=%v)", c.Faulted(), c.HasUncompletedDMA())
		}

		// Release control RPC and verify session remains completely healthy for subsequent I/O.
		close(releaseCtrl)
		if err := <-ctrlDone; err != nil {
			t.Fatalf("control RPC failed unexpectedly: %v", err)
		}
		if err := c.ExecOps([]IOOp{{Kind: OpRead, BlobHandle: 1, BufferRef: 1, Size: 4096}}, 200*time.Millisecond); err != nil {
			t.Fatalf("post-control ExecOps failed on healthy session: %v", err)
		}
	})
}

// TestConnectTimeoutOnSilentHello verifies P2 #2:
// Connect must enforce ConnectTimeout across socket connect() and initial HELLO handshake
// when a peer accepts the control connection but stays silent, without leaking native hangs.
func TestConnectTimeoutOnSilentHello(t *testing.T) {
	svcName := fmt.Sprintf("jfs_silent_%d", os.Getpid())
	sockPath := fmt.Sprintf("/tmp/xds_%s.sock", svcName)
	_ = os.Remove(sockPath)
	defer os.Remove(sockPath)

	lfd, err := syscall.Socket(syscall.AF_UNIX, syscall.SOCK_SEQPACKET|syscall.SOCK_CLOEXEC, 0)
	if err != nil {
		t.Fatalf("socket: %v", err)
	}
	defer syscall.Close(lfd)
	if err := syscall.Bind(lfd, &syscall.SockaddrUnix{Name: sockPath}); err != nil {
		t.Fatalf("bind %s: %v", sockPath, err)
	}
	if err := syscall.Listen(lfd, 4); err != nil {
		t.Fatalf("listen: %v", err)
	}

	peerDone := make(chan struct{})
	stopPeer := make(chan struct{})
	go func() {
		defer close(peerDone)
		cfd, _, aerr := syscall.Accept(lfd)
		if aerr != nil {
			return
		}
		defer syscall.Close(cfd)
		// Drain HELLO message and remain silent until test finishes.
		buf := make([]byte, 4096)
		_, _ = syscall.Read(cfd, buf)
		<-stopPeer
	}()

	start := time.Now()
	_, err = Connect(Config{
		ServiceName:    svcName,
		WorldSize:      1,
		ConnectTimeout: 60 * time.Millisecond,
	})
	elapsed := time.Since(start)
	close(stopPeer)
	<-peerDone

	if !errors.Is(err, syscall.ETIMEDOUT) {
		t.Fatalf("Connect on silent HELLO: got err=%v, want ETIMEDOUT", err)
	}
	if elapsed < 40*time.Millisecond || elapsed > 500*time.Millisecond {
		t.Fatalf("Connect timeout duration out of bounds: elapsed=%v (want ~60ms)", elapsed)
	}
}

func TestControlDisconnectPoisonsSessionImmediately(t *testing.T) {
	for _, tc := range []struct {
		name   string
		direct bool
		err    error
	}{
		{"queued_ctrl_econnreset", false, fmt.Errorf("xds get_blob: %w", syscall.ECONNRESET)},
		{"direct_ctrl_epipe", true, fmt.Errorf("xds register_gpu_buffer: %w", syscall.EPIPE)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cli := newTestDispatcherClient(4, func(ops []testPumpOp, _ []testPumpResult, _ uint32) int {
				return 0
			})
			defer cli.Close()

			var got error
			if tc.direct {
				got = cli.execDirectCallForTest(func() error { return tc.err })
			} else {
				got = cli.execControlForTest(func() error { return tc.err })
			}
			if !errors.Is(got, tc.err) {
				t.Fatalf("expected %v, got %v", tc.err, got)
			}
			select {
			case <-cli.FaultCh():
			default:
				t.Fatal("expected FaultCh to be closed immediately after control disconnect")
			}
			if !errors.Is(cli.Faulted(), tc.err) {
				t.Fatalf("expected Faulted()=%v, got %v", tc.err, cli.Faulted())
			}
			// Subsequent ExecOps must fail fast with the recorded disconnect error.
			if err := cli.ExecOps([]IOOp{{Kind: OpRead, Size: 4096}}, time.Second); !errors.Is(err, tc.err) {
				t.Fatalf("expected post-disconnect ExecOps to fail with %v, got %v", tc.err, err)
			}
		})
	}
}
