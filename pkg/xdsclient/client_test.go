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
	"bytes"
	"os"
	"testing"
	"time"
)

func TestConnectValidation(t *testing.T) {
	if _, err := Connect(Config{}); err == nil {
		t.Fatal("expected error for empty service name")
	}
	if _, err := Connect(Config{ServiceName: "nonexistent_xds_test_svc_000"}); err == nil {
		t.Fatal("expected error for nonexistent service")
	}
}

func TestLiveServiceCPUIO(t *testing.T) {
	svc := os.Getenv("JFS_TEST_XDS_SERVICE")
	if svc == "" {
		t.Skip("set JFS_TEST_XDS_SERVICE to run live xds_service integration test")
	}
	cli, err := Connect(Config{ServiceName: svc, Rank: 0, WorldSize: 1, QueueDepth: 32})
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	defer cli.Close()

	meta := cli.Meta()
	if meta.BlobSizeBytes == 0 || meta.IOUnitSize == 0 {
		t.Fatalf("invalid metadata: %+v", meta)
	}

	blob, err := cli.GetBlob(5 * time.Second)
	if err != nil {
		t.Fatalf("GetBlob: %v", err)
	}
	defer cli.ReleaseBlob(blob)

	size := meta.IOUnitSize * 16
	buf, err := cli.AllocCPUBuffer(size)
	if err != nil {
		t.Fatalf("AllocCPUBuffer: %v", err)
	}
	defer cli.FreeCPUBuffer(buf)

	want := bytes.Repeat([]byte{0x5A, 0xA5, 0x13, 0x37}, int(size/4))
	copy(buf.Data, want)

	if err := cli.ExecOps([]IOOp{{
		Kind:       OpWrite,
		BlobHandle: blob,
		BufferRef:  buf.Ref,
		Size:       size,
	}}, 5*time.Second); err != nil {
		t.Fatalf("write: %v", err)
	}

	clear(buf.Data)
	if err := cli.ExecOps([]IOOp{{
		Kind:       OpRead,
		BlobHandle: blob,
		BufferRef:  buf.Ref,
		Size:       size,
	}}, 5*time.Second); err != nil {
		t.Fatalf("read: %v", err)
	}
	if !bytes.Equal(buf.Data, want) {
		t.Fatal("readback mismatch")
	}
}
