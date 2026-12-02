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

#include "xds_batch_linux.h"

#include <errno.h>
#include <sched.h>
#include <time.h>

static inline uint64_t
jfs_xds_now_us(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)ts.tv_nsec / 1000ull;
}

static inline void
jfs_xds_cpu_relax(void)
{
#if defined(__x86_64__) || defined(__i386__)
	__builtin_ia32_pause();
#elif defined(__aarch64__)
	__asm__ __volatile__("yield" ::: "memory");
#endif
}

/*
 * Submit up to submit_count operations in a single CGO transition and immediately
 * harvest up to max_results completions. When no work was submitted and no completions
 * are ready yet, poll inside C for up to wait_us microseconds (stopping immediately if
 * wake_flag becomes non-zero so concurrent Go callers suffer zero wakeup latency).
 */
int
jfs_xds_pump(
	xds_client_t *client,
	jfs_xds_io_op_t *ops,
	uint32_t submit_count,
	const struct xds_buffer_slice *slices,
	uint32_t *submitted_out,
	struct xds_client_result *results,
	uint32_t max_results,
	uint32_t wait_us,
	const uint32_t *wake_flag)
{
	uint32_t submitted = 0;

	for (uint32_t i = 0; i < submit_count; i++) {
		jfs_xds_io_op_t *op = &ops[i];
		uint64_t req_id = 0;
		int rc;

		switch (op->kind) {
		case JFS_XDS_OP_READ:
			rc = xds_client_submit_read(
				client, op->blob_handle, op->buffer_ref,
				op->buffer_offset, op->blob_offset, op->size, &req_id);
			break;
		case JFS_XDS_OP_WRITE:
			rc = xds_client_submit_write(
				client, op->blob_handle, op->buffer_ref,
				op->buffer_offset, op->blob_offset, op->size, &req_id);
			break;
		case JFS_XDS_OP_READV:
			rc = xds_client_submit_readv(
				client, op->blob_handle, op->blob_offset,
				slices + op->slice_offset, op->slice_count, &req_id);
			break;
		case JFS_XDS_OP_WRITEV:
			rc = xds_client_submit_writev(
				client, op->blob_handle, op->blob_offset,
				slices + op->slice_offset, op->slice_count, &req_id);
			break;
		default:
			rc = -EINVAL;
			break;
		}
		op->submit_rc = rc;
		op->request_id = req_id;
		if (rc == 0) {
			submitted++;
		} else if (rc == -EAGAIN || rc == -ENOSPC) {
			break;
		}
	}

	if (submitted_out)
		*submitted_out = submitted;

	int n = xds_client_poll_burst(client, results, max_results);
	if (n != 0 || wait_us == 0)
		return n;

	uint64_t deadline = jfs_xds_now_us() + wait_us;
	uint32_t spins = 0;
	for (;;) {
		if (wake_flag && __atomic_load_n(wake_flag, __ATOMIC_ACQUIRE) != 0)
			return 0;
		n = xds_client_poll_burst(client, results, max_results);
		if (n != 0)
			return n;
		if (spins < 64) {
			jfs_xds_cpu_relax();
			spins++;
			continue;
		}
		if (jfs_xds_now_us() >= deadline)
			return 0;
		sched_yield();
	}
}
