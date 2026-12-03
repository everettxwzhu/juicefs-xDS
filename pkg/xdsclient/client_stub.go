//go:build !linux || !cgo || !xds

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
	"syscall"
	"time"
	"unsafe"
)

var ErrUnsupported = errors.New("xds client is not supported on this platform")
var ErrClosed = errors.New("xds client is closed")
var ErrTimeout = fmt.Errorf("xds io: %w", syscall.ETIMEDOUT)

const (
	CapGPUDirect      uint64 = 1 << 0
	CapWorkerPoll     uint64 = 1 << 1
	CapCPUBufferAlloc uint64 = 1 << 2
)

type OpKind uint32

const (
	OpRead   OpKind = 1
	OpWrite  OpKind = 2
	OpReadV  OpKind = 3
	OpWriteV OpKind = 4
)

type Config struct {
	ServiceName    string
	Rank           uint32
	WorldSize      uint32
	RequireDirect  bool
	QueueDepth     int
	ConnectTimeout time.Duration
}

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

type CPUBuffer struct {
	Ref  uint64
	Addr unsafe.Pointer
	Data []byte
}

type BufferSlice struct {
	BufferRef uint64
	Offset    uint64
	Length    uint64
}

type IOOp struct {
	Kind         OpKind
	BlobHandle   uintptr
	BlobOffset   uint64
	BufferRef    uint64
	BufferOffset uint64
	Size         uint64
	Slices       []BufferSlice
}

type Client struct{}

func Connect(cfg Config) (*Client, error)                              { return nil, ErrUnsupported }
func (c *Client) Meta() Metadata                                       { return Metadata{} }
func (c *Client) DirectEnabled() bool                                  { return false }
func (c *Client) Faulted() error                                       { return nil }
func (c *Client) FaultCh() <-chan struct{}                             { return nil }
func (c *Client) HasUncompletedDMA() bool                              { return false }
func (c *Client) AbortControl()                                        {}
func (c *Client) Close() error                                         { return nil }
func (c *Client) RegisterDeviceBuffer(uintptr, uint64) (uint64, error) { return 0, ErrUnsupported }
func (c *Client) UnregisterDeviceBuffer(uint64) error                  { return ErrUnsupported }
func (c *Client) AllocCPUBuffer(uint64) (*CPUBuffer, error)            { return nil, ErrUnsupported }
func (c *Client) FreeCPUBuffer(*CPUBuffer) error                       { return ErrUnsupported }
func (c *Client) GetBlob(time.Duration) (uintptr, error)               { return 0, ErrUnsupported }
func (c *Client) ReleaseBlob(uintptr) error                            { return ErrUnsupported }
func (c *Client) ExecOps([]IOOp, time.Duration) error                  { return ErrUnsupported }
