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
	for iter := 0; iter < 128; iter++ {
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
			n := len(ready)
			if n > len(results) {
				n = len(results)
			}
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
		for i := 0; i < callers; i++ {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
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
			}(i)
		}
		for j := 0; j < 2; j++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-startCh
				_ = c.Close()
			}()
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
		n := len(ready)
		if n > len(results) {
			n = len(results)
		}
		copy(results[:n], ready[:n])
		ready = ready[n:]
		return n
	}

	c := newTestDispatcherClient(32, pump)
	defer c.Close()

	const total = 512
	ops := make([]IOOp, total)
	for i := 0; i < total; i++ {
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
