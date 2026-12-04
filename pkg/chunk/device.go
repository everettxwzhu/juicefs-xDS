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

import "context"

// DeviceBuffer represents a caller-owned accelerator memory region registered with xDS.
// Hardware backend selection is negotiated and encapsulated transparently by xDS.
type DeviceBuffer struct {
	Ref   uint64
	Ptr   uintptr
	Size  uint64
	owner *xdsCache
}

// DeviceReadReq describes a contiguous byte range inside a JuiceFS slice to DMA into Dst.
// SliceID == 0 denotes a sparse hole (zero-filled).
type DeviceReadReq struct {
	SliceID  uint64
	SliceLen int
	SliceOff int
	Len      int
	Dst      *DeviceBuffer
	DstOff   uint64
}

// DeviceSourceReadError reports a source block read/decode failure (e.g. a stale slice
// removed by background compaction) observed before issuing target DMA for that block.
// Callers may invalidate chunk metadata and retry only when Retryable is true.
type DeviceSourceReadError struct {
	SliceID   uint64
	Err       error
	Retryable bool
}

func (e *DeviceSourceReadError) Error() string {
	if e.Err != nil {
		return e.Err.Error()
	}
	return "device source read error"
}

func (e *DeviceSourceReadError) Unwrap() error {
	return e.Err
}

// DeviceStore is implemented by ChunkStore instances that support direct device-memory DMA.
type DeviceStore interface {
	DeviceIOUnit() uint64
	DeviceFault() error
	RegisterDeviceBuffer(devPtr uintptr, size uint64) (*DeviceBuffer, error)
	UnregisterDeviceBuffer(buf *DeviceBuffer) error
	ReadDeviceBatch(ctx context.Context, reqs []DeviceReadReq) error
	Close() error
}
