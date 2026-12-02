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

#ifndef JFS_XDS_BATCH_LINUX_H
#define JFS_XDS_BATCH_LINUX_H

#include <stdint.h>
#include "xds/client.h"

#ifdef __cplusplus
extern "C" {
#endif

enum jfs_xds_op_kind {
	JFS_XDS_OP_READ   = 1,
	JFS_XDS_OP_WRITE  = 2,
	JFS_XDS_OP_READV  = 3,
	JFS_XDS_OP_WRITEV = 4,
};

typedef struct {
	uint32_t kind;
	uint32_t slice_count;
	uint32_t slice_offset;
	uint32_t reserved;
	uintptr_t blob_handle;
	uint64_t buffer_ref;
	uint64_t buffer_offset;
	uint64_t blob_offset;
	uint64_t size;
	uint64_t request_id;
	int32_t submit_rc;
	int32_t pad;
} jfs_xds_io_op_t;

static inline int jfs_xds_register_device_buffer(
	xds_client_t *client, uint64_t dev_addr, uint64_t size, uint64_t *buffer_ref_out) {
	return xds_client_register_gpu_buffer(client, (void *)(uintptr_t)dev_addr, size, buffer_ref_out);
}

int jfs_xds_pump(
	xds_client_t *client,
	jfs_xds_io_op_t *ops,
	uint32_t submit_count,
	const struct xds_buffer_slice *slices,
	uint32_t *submitted_out,
	struct xds_client_result *results,
	uint32_t max_results,
	uint32_t wait_us,
	const uint32_t *wake_flag);

#ifdef __cplusplus
}
#endif

#endif /* JFS_XDS_BATCH_LINUX_H */
