#!/usr/bin/env python3
"""Real-hardware GPU 7 correctness and benchmark suite for JuiceFS + xDS.

This test harness acts as an external GPU application: it uses ctypes + libcuda.so.1
solely to allocate/verify GPU 7 VRAM and implement H2D baselines, while JuiceFS itself
remains 100% hardware-backend agnostic.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import hashlib
import io
import json
import os
import resource
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk/python/juicefs"))
import juicefs  # noqa: E402


# ---------------------------------------------------------------------------
# External GPU 7 helper (simulates caller application owning device VRAM)
# ---------------------------------------------------------------------------

class CudaGPU:
    def __init__(self, device_index: int = 7):
        self.device_index = device_index
        self.lib = C.CDLL(os.environ.get("XDS_TEST_CUDA_LIBRARY", "libcuda.so.1"))
        self.ctx = C.c_void_p()
        self._call("cuInit", [C.c_uint], 0)
        name = C.create_string_buffer(256)
        bdf = C.create_string_buffer(32)
        self._call("cuDeviceGetName", [C.c_void_p, C.c_int, C.c_int], name, 256, device_index)
        self._call("cuDeviceGetPCIBusId", [C.c_void_p, C.c_int, C.c_int], bdf, 32, device_index)
        self.name = name.value.decode()
        self.bdf = bdf.value.decode()
        self._call("cuCtxCreate_v2", [C.POINTER(C.c_void_p), C.c_uint, C.c_int],
                   C.byref(self.ctx), 0, device_index)

    def _call(self, name, argtypes, *args):
        fn = getattr(self.lib, name)
        fn.argtypes = argtypes
        fn.restype = C.c_int
        rc = fn(*args)
        if rc != 0:
            raise RuntimeError(f"{name} failed with CUDA error {rc}")

    def alloc(self, size: int) -> int:
        ptr = C.c_uint64()
        self._call("cuMemAlloc_v2", [C.POINTER(C.c_uint64), C.c_size_t], C.byref(ptr), size)
        return ptr.value

    def free(self, ptr: int):
        if ptr:
            self._call("cuMemFree_v2", [C.c_uint64], ptr)

    def memset(self, ptr: int, val: int, size: int):
        self._call("cuMemsetD8_v2", [C.c_uint64, C.c_ubyte, C.c_size_t], ptr, val, size)
        self.sync()

    def dtoh(self, ptr: int, size: int) -> bytes:
        buf = (C.c_ubyte * size)()
        self._call("cuMemcpyDtoH_v2", [C.c_void_p, C.c_uint64, C.c_size_t], buf, ptr, size)
        return bytes(buf)

    def htod_ptr(self, dst_ptr: int, src_ptr: int, size: int):
        self._call("cuMemcpyHtoD_v2", [C.c_uint64, C.c_void_p, C.c_size_t], dst_ptr, C.c_void_p(src_ptr), size)

    def set_current(self):
        self._call("cuCtxSetCurrent", [C.c_void_p], self.ctx)

    def create_stream(self):
        st = C.c_void_p()
        self._call("cuStreamCreate", [C.POINTER(C.c_void_p), C.c_uint], C.byref(st), 1)  # CU_STREAM_NON_BLOCKING
        return st

    def destroy_stream(self, st):
        if st:
            self._call("cuStreamDestroy_v2", [C.c_void_p], st)

    def stream_sync(self, st):
        self._call("cuStreamSynchronize", [C.c_void_p], st)

    def htod_async(self, dst_ptr: int, src_ptr: int, size: int, st):
        self._call("cuMemcpyHtoDAsync_v2", [C.c_uint64, C.c_void_p, C.c_size_t, C.c_void_p],
                   dst_ptr, C.c_void_p(src_ptr), size, st)

    def create_event(self):
        ev = C.c_void_p()
        self._call("cuEventCreate", [C.POINTER(C.c_void_p), C.c_uint], C.byref(ev), 2)  # CU_EVENT_DISABLE_TIMING
        return ev

    def destroy_event(self, ev):
        if ev:
            self._call("cuEventDestroy_v2", [C.c_void_p], ev)

    def event_record(self, ev, st):
        self._call("cuEventRecord", [C.c_void_p, C.c_void_p], ev, st)

    def event_sync(self, ev):
        self._call("cuEventSynchronize", [C.c_void_p], ev)

    def alloc_pinned(self, size: int) -> int:
        ptr = C.c_void_p()
        self._call("cuMemHostAlloc", [C.POINTER(C.c_void_p), C.c_size_t, C.c_uint], C.byref(ptr), size, 0)
        return ptr.value

    def free_pinned(self, ptr: int):
        if ptr:
            self._call("cuMemFreeHost", [C.c_void_p], C.c_void_p(ptr))

    def sync(self):
        self._call("cuCtxSynchronize", [])

    def close(self):
        if self.ctx:
            self._call("cuCtxDestroy_v2", [C.c_void_p], self.ctx)
            self.ctx = None


libc = C.CDLL("libc.so.6", use_errno=True)
libc.pread.argtypes = [C.c_int, C.c_void_p, C.c_size_t, C.c_int64]
libc.pread.restype = C.c_ssize_t
libc.malloc.argtypes = [C.c_size_t]
libc.malloc.restype = C.c_void_p
libc.free.argtypes = [C.c_void_p]
libc.free.restype = None
libc.syncfs.argtypes = [C.c_int]
libc.syncfs.restype = C.c_int


def pread_full(fd: int, ptr: int, length: int, offset: int):
    done = 0
    while done < length:
        n = libc.pread(fd, C.c_void_p(ptr + done), length - done, offset + done)
        if n < 0:
            err = C.get_errno()
            raise OSError(err, os.strerror(err))
        if n == 0:
            break
        done += n
    return done


def deterministic_bytes(seed: int, size: int) -> bytes:
    """Fast deterministic non-trivial byte pattern (8 KiB tile repeated with per-page counter XOR)."""
    tile_sz = 4096
    h = hashlib.sha256(f"jfs-xds-{seed}".encode()).digest()
    base_tile = bytearray()
    for i in range(tile_sz // 32):
        base_tile.extend(hashlib.sha256(h + i.to_bytes(4, "little")).digest())
    out = bytearray(size)
    mv = memoryview(out)
    pos = 0
    page = 0
    while pos < size:
        take = min(tile_sz, size - pos)
        mv[pos:pos + take] = base_tile[:take]
        # Stamp unique page index into first 8 bytes so shifted/corrupted reads are immediately caught.
        stamp = ((seed << 32) ^ page).to_bytes(8, "little")
        st_len = min(8, take)
        mv[pos:pos + st_len] = stamp[:st_len]
        pos += take
        page += 1
    return bytes(out)


def verify_vram_hash(gpu: CudaGPU, vram_ptr: int, size: int, expected_sha256: str, chunk_sz: int = 32 << 20):
    h = hashlib.sha256()
    off = 0
    while off < size:
        take = min(chunk_sz, size - off)
        h.update(gpu.dtoh(vram_ptr + off, take))
        off += take
    got = h.hexdigest()
    if got != expected_sha256:
        raise AssertionError(f"VRAM SHA-256 mismatch: got={got} want={expected_sha256}")


def write_jfs_file(client: juicefs.Client, path: str, data: bytes, chunk_sz: int = 8 << 20):
    if client.exists(path):
        client.remove(path)
    with client.open(path, "wb", buffering=0) as f:
        mv = memoryview(data)
        off = 0
        while off < len(data):
            take = min(chunk_sz, len(data) - off)
            f.write(mv[off:off + take])
            off += take


def write_large_pattern_file(client: juicefs.Client, path: str, total_size: int, seed: int) -> str:
    """Stream-write a large file (up to 1 GiB+) to JuiceFS and return its SHA-256."""
    if client.exists(path):
        client.remove(path)
    h = hashlib.sha256()
    chunk_sz = 16 << 20
    with client.open(path, "wb", buffering=0) as f:
        off = 0
        idx = 0
        while off < total_size:
            take = min(chunk_sz, total_size - off)
            blk = deterministic_bytes(seed + idx, take)
            h.update(blk)
            f.write(blk)
            off += take
            idx += 1
    return h.hexdigest()


def sync_ext4_mount(mount_path: str = "/mnt/jfs-ext4-data"):
    fd = os.open(mount_path, os.O_RDONLY)
    try:
        libc.syncfs(fd)
    finally:
        os.close(fd)


def drop_os_caches(extra_fds=()):
    """Evict OS page cache for all JuiceFS ext4 data/cache files and open FUSE fds."""
    for fd in extra_fds:
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
    for root_dir in ("/mnt/jfs-ext4-data/bucket", "/mnt/jfs-ext4-data/sdk-cache", "/mnt/jfs-ext4-data/fuse-cache"):
        if not os.path.isdir(root_dir):
            continue
        for dp, _, fns in os.walk(root_dir):
            for fn in fns:
                p = os.path.join(dp, fn)
                try:
                    fd = os.open(p, os.O_RDONLY)
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    os.close(fd)
                except OSError:
                    pass


def get_proc_cpu_time() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


CLK_TCK = os.sysconf(os.sysconf_names["SC_CLK_TCK"])


def get_pids_cpu_time(pids) -> float:
    total = 0.0
    for pid in pids:
        try:
            with open(f"/proc/{pid}/stat", "r") as f:
                s = f.read()
            # Fields after last ')': index 11 = utime, 12 = stime
            rest = s[s.rfind(")") + 2:].split()
            total += (int(rest[11]) + int(rest[12])) / CLK_TCK
        except OSError:
            pass
    return total


def find_daemon_pids(pattern: str) -> list:
    res = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    if res.returncode != 0:
        return []
    me = os.getpid()
    return [int(x) for x in res.stdout.split() if x.isdigit() and int(x) != me]


def pct(sorted_vals, p: float) -> float:
    idx = min(len(sorted_vals) - 1, max(0, int((len(sorted_vals) - 1) * p)))
    return sorted_vals[idx]


# ---------------------------------------------------------------------------
# Correctness verification matrix (Section 6.3)
# ---------------------------------------------------------------------------

def run_correctness(gpu: CudaGPU, meta_url: str, meta_lz4_url: str, service: str) -> list:
    checks = []

    def record(name: str, detail: str = ""):
        checks.append({"name": name, "passed": True, "detail": detail})
        print(f"[PASS] {name} {detail}", flush=True)

    client = juicefs.Client(
        name="jfs-xds-test",
        meta=meta_url,
        xds_service=service,
        xds_rank=0,
        xds_world_size=1,
        xds_queue_depth=64,
        no_usage_report=True,
        open_cache="60s",
    )
    try:
        if client.exists("/corr"):
            client.rmr("/corr")
        client.makedirs("/corr", exist_ok=True)

        # 1. Cold & Warm aligned reads across 4 KiB .. 1 GiB
        max_vram = 1 << 30  # 1 GiB reusable GPU 7 buffer
        vram_ptr = gpu.alloc(max_vram)
        try:
            with client.register_device_buffer(vram_ptr, max_vram) as dev_buf:
                sizes = [
                    ("4KiB", 4 << 10),
                    ("64KiB", 64 << 10),
                    ("1MiB", 1 << 20),
                    ("4MiB", 4 << 20),
                    ("64MiB", 64 << 20),
                    ("256MiB", 256 << 20),
                    ("1GiB", 1 << 30),
                ]
                for label, sz in sizes:
                    p = f"/corr/aligned_{label}.bin"
                    want_sha = write_large_pattern_file(client, p, sz, seed=100 + sz)
                    # Evict explicitly so <BlockSize files (pre-cached during upload) truly exercise cold miss.
                    client.warmup(p, evict=True)
                    pre_chk = client.warmup(p, check=True)
                    assert pre_chk.get("Locations", {}).get(f"xds:{service}", 0) == 0, f"{label} still cached: {pre_chk}"
                    with client.open(p, "rb", buffering=0) as f:
                        # True cold miss
                        gpu.memset(vram_ptr, 0xA5, min(sz, 4 << 20))
                        n = f.pread_device(dev_buf, length=sz, file_offset=0, buf_offset=0)
                        assert n == sz, f"{label} cold n={n} != {sz}"
                        verify_vram_hash(gpu, vram_ptr, sz, want_sha)
                        post_chk = client.warmup(p, check=True)
                        assert post_chk.get("Locations", {}).get(f"xds:{service}", 0) == sz, f"{label} not cached after cold: {post_chk}"
                        # Warm hit
                        gpu.memset(vram_ptr, 0x5A, min(sz, 4 << 20))
                        n = f.pread_device(dev_buf, length=sz, file_offset=0, buf_offset=0)
                        assert n == sz, f"{label} warm n={n} != {sz}"
                        verify_vram_hash(gpu, vram_ptr, sz, want_sha)
                    record(f"aligned_cold_warm_{label}", f"bytes={sz} verified_cold_evict=true")

                # 2. Non-4KiB tail (10 MiB + 123) + adjacent VRAM sentinel preservation
                tail_sz = (10 << 20) + 123
                tail_data = deterministic_bytes(201, tail_sz)
                write_jfs_file(client, "/corr/tail.bin", tail_data)
                span = 12 << 20
                gpu.memset(vram_ptr, 0xA5, span)
                with client.open("/corr/tail.bin", "rb", buffering=0) as f:
                    n = f.pread_device(dev_buf, length=tail_sz, file_offset=0, buf_offset=4096)
                    assert n == tail_sz
                got = gpu.dtoh(vram_ptr, span)
                assert got[:4096] == b"\xA5" * 4096, "leading sentinel corrupted"
                assert got[4096:4096 + tail_sz] == tail_data, "tail payload mismatch"
                assert got[4096 + tail_sz:] == b"\xA5" * (span - 4096 - tail_sz), "trailing sentinel corrupted"
                record("non_4k_tail_and_sentinels", f"len={tail_sz}")

                # 3. Unaligned file offset (513) & unaligned dst offset (777)
                gpu.memset(vram_ptr, 0xCC, 256 << 10)
                with client.open("/corr/tail.bin", "rb", buffering=0) as f:
                    n = f.pread_device(dev_buf, length=123456, file_offset=513, buf_offset=777)
                    assert n == 123456
                got = gpu.dtoh(vram_ptr, 256 << 10)
                assert got[:777] == b"\xCC" * 777
                assert got[777:777 + 123456] == tail_data[513:513 + 123456]
                assert got[777 + 123456:] == b"\xCC" * ((256 << 10) - 777 - 123456)
                record("unaligned_file_and_vram_offset", "file_off=513 dst_off=777 len=123456")

                # 4. Fragmented non-aligned slices + middle overwrite
                frag_path = "/corr/frag.bin"
                if client.exists(frag_path):
                    client.remove(frag_path)
                expected_frag = bytearray()
                parts = [deterministic_bytes(300 + i, sz) for i, sz in enumerate((3333, 5555, 7777, 11111, 20000))]
                with client.open(frag_path, "wb", buffering=0) as f:
                    for part in parts:
                        f.write(part)
                        expected_frag.extend(part)
                patch = deterministic_bytes(399, 4444)
                with client.open(frag_path, "r+b", buffering=0) as f:
                    f.seek(1000)
                    f.write(patch)
                expected_frag[1000:1000 + len(patch)] = patch
                gpu.memset(vram_ptr, 0xEE, 64 << 10)
                with client.open(frag_path, "rb", buffering=0) as f:
                    n = f.pread_device(dev_buf, length=len(expected_frag), file_offset=0, buf_offset=0)
                    assert n == len(expected_frag)
                got = gpu.dtoh(vram_ptr, 64 << 10)
                assert got[:len(expected_frag)] == bytes(expected_frag)
                assert got[len(expected_frag):] == b"\xEE" * ((64 << 10) - len(expected_frag))
                record("fragmented_non_aligned_slices", f"len={len(expected_frag)}")

                # 5. Sparse hole file
                sparse_path = "/corr/sparse.bin"
                if client.exists(sparse_path):
                    client.remove(sparse_path)
                head_b = deterministic_bytes(401, 64 << 10)
                tail_b = deterministic_bytes(402, 64 << 10)
                hole_off = 16 << 20
                with client.open(sparse_path, "wb", buffering=0) as f:
                    f.write(head_b)
                    f.seek(hole_off)
                    f.write(tail_b)
                total_sparse = hole_off + len(tail_b)
                gpu.memset(vram_ptr, 0xA5, total_sparse)
                with client.open(sparse_path, "rb", buffering=0) as f:
                    n = f.pread_device(dev_buf, length=total_sparse, file_offset=0, buf_offset=0)
                    assert n == total_sparse
                got = gpu.dtoh(vram_ptr, total_sparse)
                assert got[:len(head_b)] == head_b
                assert got[len(head_b):hole_off] == b"\x00" * (hole_off - len(head_b))
                assert got[hole_off:total_sparse] == tail_b
                record("sparse_hole_zero_fill", f"total={total_sparse}")

                # 6. Dirty write flush before pread_device on same open handle
                dirty_path = "/corr/dirty.bin"
                if client.exists(dirty_path):
                    client.remove(dirty_path)
                dirty_data = deterministic_bytes(501, 8 << 20)
                with client.open(dirty_path, "w+b", buffering=0) as f:
                    f.write(dirty_data)
                    gpu.memset(vram_ptr, 0, len(dirty_data))
                    n = f.pread_device(dev_buf, length=len(dirty_data), file_offset=0, buf_offset=0)
                    assert n == len(dirty_data)
                    assert gpu.dtoh(vram_ptr, len(dirty_data)) == dirty_data
                record("dirty_write_flush_before_pread_device", f"len={len(dirty_data)}")

                # 7. Sequential read_device + seek
                with client.open(dirty_path, "rb", buffering=0) as f:
                    f.seek(1 << 20)
                    n1 = f.read_device(dev_buf, length=3 << 20, buf_offset=0)
                    n2 = f.read_device(dev_buf, length=4 << 20, buf_offset=3 << 20)
                    assert n1 == (3 << 20) and n2 == (4 << 20)
                    assert f.tell() == (8 << 20)
                    assert gpu.dtoh(vram_ptr, 7 << 20) == dirty_data[1 << 20:]
                record("sequential_read_device_and_seek")

                # 8. Warmup / Check / Evict integration
                wu_path = "/corr/warmup.bin"
                wu_data = deterministic_bytes(601, 16 << 20)
                write_jfs_file(client, wu_path, wu_data)
                r0 = client.warmup(wu_path, check=True)
                assert r0.get("Locations", {}).get(f"xds:{service}", 0) == 0, f"unexpected pre-cached: {r0}"
                client.warmup(wu_path, threads=4)
                r1 = client.warmup(wu_path, check=True)
                assert r1.get("Locations", {}).get(f"xds:{service}", 0) == len(wu_data), f"not cached: {r1}"
                gpu.memset(vram_ptr, 0, len(wu_data))
                with client.open(wu_path, "rb", buffering=0) as f:
                    assert f.pread_device(dev_buf, length=len(wu_data), file_offset=0, buf_offset=0) == len(wu_data)
                assert gpu.dtoh(vram_ptr, len(wu_data)) == wu_data
                client.warmup(wu_path, evict=True)
                r2 = client.warmup(wu_path, check=True)
                assert r2.get("Locations", {}).get(f"xds:{service}", 0) == 0, f"not evicted: {r2}"
                gpu.memset(vram_ptr, 0, len(wu_data))
                with client.open(wu_path, "rb", buffering=0) as f:
                    assert f.pread_device(dev_buf, length=len(wu_data), file_offset=0, buf_offset=0) == len(wu_data)
                assert gpu.dtoh(vram_ptr, len(wu_data)) == wu_data
                record("warmup_check_evict_integration", f"cached_bytes={r1.get('Locations')}")

                # 9. Cross-file pread_device_batch (8 files x 8 slices = 64 requests)
                batch_files = []
                batch_data = []
                for idx in range(8):
                    bp = f"/corr/batch_{idx}.bin"
                    bd = deterministic_bytes(700 + idx, 4 << 20)
                    write_jfs_file(client, bp, bd)
                    batch_data.append(bd)
                    batch_files.append(client.open(bp, "rb", buffering=0))
                try:
                    reqs = []
                    slot_sz = 256 << 10
                    for i in range(64):
                        fi = i % 8
                        foff = ((i // 8) * 512) << 10
                        doff = i * slot_sz
                        reqs.append((batch_files[fi], foff, dev_buf, doff, slot_sz))
                    gpu.memset(vram_ptr, 0, 64 * slot_sz)
                    counts = client.pread_device_batch(reqs)
                    assert counts == [slot_sz] * 64
                    got = gpu.dtoh(vram_ptr, 64 * slot_sz)
                    for i in range(64):
                        fi = i % 8
                        foff = ((i // 8) * 512) << 10
                        doff = i * slot_sz
                        assert got[doff:doff + slot_sz] == batch_data[fi][foff:foff + slot_sz], f"batch req {i} mismatch"
                finally:
                    for bf in batch_files:
                        bf.close()
                record("cross_file_pread_device_batch", "reqs=64")

                # 15. Bypass isolation & local bcache reuse on GPU 7:
                #     - CPU read must land ONLY in bcache ("memory"), never polluting xds:<service>.
                #     - Subsequent GPU pread_device promotes into xds:<service> and verifies data.
                #     - GPU cold read of a fresh file must land ONLY in xds:<service>, never polluting bcache.
                bp_cpu = "/corr/bypass_cpu.bin"
                bp_cpu_data = deterministic_bytes(951, 4 << 20)
                write_jfs_file(client, bp_cpu, bp_cpu_data)
                client.warmup(bp_cpu, evict=True)
                with client.open(bp_cpu, "rb", buffering=0) as f:
                    assert f.read() == bp_cpu_data
                chk_cpu = client.warmup(bp_cpu, check=True)
                assert chk_cpu.get("Locations", {}).get(f"xds:{service}", 0) == 0, f"CPU read polluted xDS: {chk_cpu}"
                assert chk_cpu.get("Locations", {}).get("memory", 0) == len(bp_cpu_data), f"CPU read missing in bcache: {chk_cpu}"
                gpu.memset(vram_ptr, 0, len(bp_cpu_data))
                with client.open(bp_cpu, "rb", buffering=0) as f:
                    assert f.pread_device(dev_buf, length=len(bp_cpu_data), file_offset=0, buf_offset=0) == len(bp_cpu_data)
                assert gpu.dtoh(vram_ptr, len(bp_cpu_data)) == bp_cpu_data
                chk_after = client.warmup(bp_cpu, check=True)
                assert chk_after.get("Locations", {}).get(f"xds:{service}", 0) == len(bp_cpu_data), f"not in xDS after GPU read: {chk_after}"

                bp_gpu = "/corr/bypass_gpu.bin"
                bp_gpu_data = deterministic_bytes(952, 4 << 20)
                write_jfs_file(client, bp_gpu, bp_gpu_data)
                client.warmup(bp_gpu, evict=True)
                gpu.memset(vram_ptr, 0, len(bp_gpu_data))
                with client.open(bp_gpu, "rb", buffering=0) as f:
                    assert f.pread_device(dev_buf, length=len(bp_gpu_data), file_offset=0, buf_offset=0) == len(bp_gpu_data)
                assert gpu.dtoh(vram_ptr, len(bp_gpu_data)) == bp_gpu_data
                chk_gpu = client.warmup(bp_gpu, check=True)
                assert chk_gpu.get("Locations", {}).get(f"xds:{service}", 0) == len(bp_gpu_data), f"GPU read missing in xDS: {chk_gpu}"
                assert chk_gpu.get("Locations", {}).get("memory", 0) == 0, f"GPU cold read polluted bcache: {chk_gpu}"
                client.warmup(bp_gpu, evict=True)
                chk_ev = client.warmup(bp_gpu, check=True)
                assert chk_ev.get("MissBytes", 0) == len(bp_gpu_data), f"evict left residual cache: {chk_ev}"
                record("bypass_cpu_isolation_and_reuse", "cpu->memory only, gpu->xds only, reuse+evict verified")

                # 10. 8-thread concurrent pread_device on a single shared File handle
                conc_path = "/corr/conc.bin"
                conc_data = deterministic_bytes(801, 32 << 20)
                write_jfs_file(client, conc_path, conc_data)
                gpu.memset(vram_ptr, 0, len(conc_data))
                errs = []
                with client.open(conc_path, "rb", buffering=0) as shared_f:
                    def worker(tid):
                        try:
                            off = tid * (4 << 20)
                            for _ in range(4):
                                n = shared_f.pread_device(dev_buf, length=4 << 20, file_offset=off, buf_offset=off)
                                assert n == (4 << 20)
                        except BaseException as e:
                            errs.append(e)
                    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join()
                assert not errs, f"concurrent errors: {errs}"
                assert gpu.dtoh(vram_ptr, len(conc_data)) == conc_data
                record("concurrent_8threads_single_file", "32MiB x 4 iters")

            # 11. Duck-typed tensor objects (read_to_tensor)
            sub_sz = 4 << 20
            sub_ptr = gpu.alloc(sub_sz)
            try:
                class DuckTensor:
                    def __init__(self, p, n):
                        self._p, self._n = p, n
                    def data_ptr(self): return self._p
                    def numel(self): return self._n // 4
                    def element_size(self): return 4
                    def is_contiguous(self): return True

                class DuckCudaArray:
                    def __init__(self, p, n):
                        self.__cuda_array_interface__ = {
                            "data": (p, False),
                            "shape": (n // 4,),
                            "typestr": "<u4",
                            "strides": None,
                        }

                gpu.memset(sub_ptr, 0, sub_sz)
                with client.open(conc_path, "rb", buffering=0) as f:
                    n = f.read_to_tensor(DuckTensor(sub_ptr, sub_sz), file_offset=0)
                    assert n == sub_sz
                assert gpu.dtoh(sub_ptr, sub_sz) == conc_data[:sub_sz]

                gpu.memset(sub_ptr, 0, sub_sz)
                with client.open(conc_path, "rb", buffering=0) as f:
                    n = f.read_to_tensor(DuckCudaArray(sub_ptr, sub_sz), file_offset=4 << 20)
                    assert n == sub_sz
                assert gpu.dtoh(sub_ptr, sub_sz) == conc_data[4 << 20:8 << 20]
                record("duck_typed_read_to_tensor", "data_ptr + __cuda_array_interface__")

                # 14. Live SDK boundary protections (write-only batch, readonly array, size bounds)
                with client.open("/corr/wo_check.bin", "wb", buffering=0) as wf:
                    wf.write(b"1234" * 1024)
                    with client.register_device_buffer(sub_ptr, sub_sz) as sbuf:
                        for fn in (
                            lambda: wf.pread_device(sbuf, length=4096),
                            lambda: client.pread_device_batch([(wf, 0, sbuf, 0, 4096)]),
                        ):
                            try:
                                fn()
                                raise AssertionError("write-only device read should fail")
                            except io.UnsupportedOperation:
                                pass
                ro_arr = type("RO", (), {"__cuda_array_interface__": {
                    "data": (sub_ptr, True), "shape": (1024,), "typestr": "<u4", "strides": None,
                }})()
                try:
                    client.register_device_buffer(ro_arr)
                    raise AssertionError("read-only array registration should fail")
                except ValueError:
                    pass
                record("live_sdk_boundary_protections", "write_only_batch + readonly_array")
            finally:
                gpu.free(sub_ptr)

        finally:
            gpu.free(vram_ptr)
    finally:
        client.close(terminate=True)

    # 12. LZ4 compressed volume end-to-end
    lz4_cli = juicefs.Client(
        name="jfs-xds-lz4",
        meta=meta_lz4_url,
        xds_service=service,
        xds_rank=0,
        xds_world_size=1,
        xds_queue_depth=64,
        no_usage_report=True,
    )
    lz4_ptr = gpu.alloc(20 << 20)
    try:
        # Mix highly compressible and incompressible regions + non-4KiB tail
        lz4_data = (b"JUICEFS_XDS_COMPRESSIBLE_BLOCK__" * ((8 << 20) // 32)) + deterministic_bytes(901, (8 << 20) + 321)
        write_jfs_file(lz4_cli, "/lz4_test.bin", lz4_data)
        with lz4_cli.register_device_buffer(lz4_ptr, 20 << 20) as dbuf:
            with lz4_cli.open("/lz4_test.bin", "rb", buffering=0) as f:
                for pass_name in ("cold", "warm"):
                    gpu.memset(lz4_ptr, 0xA5, 20 << 20)
                    n = f.pread_device(dbuf, length=len(lz4_data), file_offset=0, buf_offset=0)
                    assert n == len(lz4_data), f"lz4 {pass_name}: n={n}"
                    got = gpu.dtoh(lz4_ptr, len(lz4_data) + 4096)
                    assert got[:len(lz4_data)] == lz4_data, f"lz4 {pass_name} mismatch"
                    assert got[len(lz4_data):] == b"\xA5" * 4096, f"lz4 {pass_name} sentinel mismatch"
        record("lz4_compressed_volume_cold_and_warm", f"len={len(lz4_data)}")
    finally:
        gpu.free(lz4_ptr)
        lz4_cli.close(terminate=True)

    # 13. High-pressure concurrent eviction on GPU 7:
    # With blob_size=64M, xds_cache_size="32M" rounds up to 1 blob = 16 slots = 2 reserved + 14 data slots.
    # cache_size="0" also exercises zero-bcache + xDS bypass mode on GPU 7.
    # Working set is 128M = 32 x 4 MiB blocks (> 14 data slots), guaranteeing heavy eviction.
    evict_cli = juicefs.Client(
        name="jfs-xds-test",
        meta=meta_url,
        xds_service=service,
        cache_size="0",
        xds_cache_size="32M",
        xds_rank=0,
        xds_world_size=1,
        xds_queue_depth=64,
        no_usage_report=True,
    )
    evict_ptr = gpu.alloc(64 << 20)
    try:
        ws_path = "/corr/evict_128m.bin"
        ws_blocks = [deterministic_bytes(1000 + i, 4 << 20) for i in range(32)]
        write_jfs_file(evict_cli, ws_path, b"".join(ws_blocks))
        evict_cli.warmup(ws_path, evict=True)
        with evict_cli.register_device_buffer(evict_ptr, 64 << 20) as dbuf:
            with evict_cli.open(ws_path, "rb", buffering=0) as f:
                errs = []
                verified_rounds = [0] * 8
                def evict_worker(tid):
                    try:
                        gpu.set_current()
                        dst_off = tid * (4 << 20)
                        for it in range(12):
                            blk_idx = (tid * 5 + it * 3) % 32
                            n = f.pread_device(dbuf, length=4 << 20, file_offset=blk_idx * (4 << 20), buf_offset=dst_off)
                            assert n == (4 << 20)
                            # Verify EVERY single iteration's 4 MiB payload directly from GPU 7 VRAM!
                            got = gpu.dtoh(evict_ptr + dst_off, 4 << 20)
                            assert got == ws_blocks[blk_idx], f"eviction mismatch tid={tid} iter={it} blk={blk_idx}"
                            verified_rounds[tid] += 1
                    except BaseException as e:
                        errs.append(e)
                threads = [threading.Thread(target=evict_worker, args=(i,)) for i in range(8)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                assert not errs, f"eviction stress errors: {errs}"
                assert sum(verified_rounds) == 96, f"expected 96 verified rounds, got {sum(verified_rounds)}"
        chk = evict_cli.warmup(ws_path, check=True)
        cached_bytes = chk.get("Locations", {}).get(f"xds:{service}", 0)
        # 1 blob (64 MiB) - 2 reserved slots (8 MiB) = at most 14 data slots (56 MiB) < 128 MiB working set.
        assert 0 < cached_bytes <= (56 << 20), f"expected bounded eviction <= 56 MiB, got {cached_bytes}"
        record("high_pressure_eviction_gpu7",
               f"1_blob=14_data_slots working_set=32_blocks verified_rounds=96 cached_after={cached_bytes>>20}MiB")
    finally:
        gpu.free(evict_ptr)
        evict_cli.close(terminate=True)

    return checks


# ---------------------------------------------------------------------------
# Performance benchmark suite (Section 6.4: vs Baselines 1, 2, 3)
# ---------------------------------------------------------------------------

def run_benchmarks(gpu: CudaGPU, meta_url: str, service: str, fuse_mp: str, sdk_cache_dir: str, sudo_pass: str) -> dict:
    results = {}

    # Prepare dataset files once (using a plain JuiceFS client)
    prep = juicefs.Client(
        name="jfs-xds-test",
        meta=meta_url,
        cache_dir="memory",
        cache_size="64M",
        no_usage_report=True,
    )
    try:
        if not prep.exists("/bench"):
            prep.makedirs("/bench", exist_ok=True)
        for label, sz in [("64M", 64 << 20), ("256M", 256 << 20), ("1G", 1 << 30)]:
            p = f"/bench/seq_{label}.bin"
            if not prep.exists(p) or prep.stat(p).st_size != sz:
                print(f"[PREP] creating {p} ({sz >> 20} MiB)...", flush=True)
                write_large_pattern_file(prep, p, sz, seed=2000 + (sz >> 20))
        for i in range(16):
            p = f"/bench/blk_{i}.bin"
            sz = 16 << 20
            if not prep.exists(p) or prep.stat(p).st_size != sz:
                write_large_pattern_file(prep, p, sz, seed=3000 + i)
    finally:
        prep.close(terminate=True)
    sync_ext4_mount("/mnt/jfs-ext4-data")

    # Deterministic random offset lists inside /bench/seq_256M.bin
    rand64k_offs = [((i * 1543 + 17) % (256 * 16)) * (64 << 10) for i in range(256)]   # 256 x 64 KiB = 16 MiB
    rand256k_offs = [((i * 389 + 7) % (256 * 4)) * (256 << 10) for i in range(256)]    # 256 x 256 KiB = 64 MiB

    vram_size = 1 << 30
    vram_ptr = gpu.alloc(vram_size)
    pinned_ptr = gpu.alloc_pinned(vram_size)
    pageable_ptr = libc.malloc(vram_size)
    assert pageable_ptr, "malloc failed"

    xds_pids = find_daemon_pids(f"xds_service --service-name {service}")
    fuse_pids = find_daemon_pids(f"juicefs mount.*{fuse_mp}") if fuse_mp else []
    assert xds_pids, f"could not locate xds_service PID for --service-name {service}"
    if fuse_mp and os.path.isdir(os.path.join(fuse_mp, "bench")):
        assert fuse_pids, f"could not locate FUSE daemon PID for {fuse_mp}"

    def measure_series(iters_fn, total_bytes: int, reps: int, prep_fn=None, cleanup_fn=None, daemon_pids=(), expect_daemon: bool = False):
        lats = []
        cli_cpus = []
        svc_cpus = []
        for _ in range(reps):
            state = prep_fn() if prep_fn is not None else None
            try:
                c0 = get_proc_cpu_time()
                s0 = get_pids_cpu_time(daemon_pids) if daemon_pids else 0.0
                t0 = time.perf_counter()
                iters_fn(state) if prep_fn is not None else iters_fn()
                t1 = time.perf_counter()
                c1 = get_proc_cpu_time()
                s1 = get_pids_cpu_time(daemon_pids) if daemon_pids else 0.0
                lats.append(t1 - t0)
                cli_cpus.append(max(0.0, c1 - c0))
                svc_cpus.append(max(0.0, s1 - s0))
            finally:
                if cleanup_fn is not None:
                    cleanup_fn(state)
        lats_sorted = sorted(lats)
        med = statistics.median(lats_sorted)
        p95 = pct(lats_sorted, 0.95)
        p99 = pct(lats_sorted, 0.99)
        gib_s = (total_bytes / (1 << 30)) / med
        cli_pct = 100.0 * statistics.median(cli_cpus) / med if med > 0 else 0.0
        if expect_daemon and not daemon_pids:
            svc_pct = None
            tot_pct = None
        else:
            svc_pct = round(100.0 * statistics.median(svc_cpus) / med, 1) if med > 0 else 0.0
            tot_pct = round(cli_pct + svc_pct, 1)
        return {
            "bytes": total_bytes,
            "reps": reps,
            "median_s": round(med, 6),
            "p95_s": round(p95, 6),
            "p99_s": round(p99, 6),
            "gib_per_s": round(gib_s, 3),
            "client_cpu_pct": round(cli_pct, 1),
            "service_cpu_pct": svc_pct,
            "total_cpu_pct": tot_pct,
        }

    try:
        # -------------------------------------------------------------------
        # Group A: JuiceFS + xDS (Warm & Cold)
        # -------------------------------------------------------------------
        print("\n=== Benchmarking: JuiceFS + xDS ===", flush=True)
        xds_cli = juicefs.Client(
            name="jfs-xds-test",
            meta=meta_url,
            xds_service=service,
            xds_rank=0,
            xds_world_size=1,
            xds_queue_depth=64,
            no_usage_report=True,
            open_cache="300s",
        )
        try:
            with xds_cli.register_device_buffer(vram_ptr, vram_size) as dev_buf:
                results["jfs_xds_warm"] = {}
                results["jfs_xds_cold"] = {}

                # Sequential 64M, 256M, 1G
                for label, sz, warm_reps, cold_reps in [
                    ("seq_64M", 64 << 20, 30, 5),
                    ("seq_256M", 256 << 20, 20, 5),
                    ("seq_1G", 1 << 30, 10, 3),
                ]:
                    p = f"/bench/{label}.bin"
                    def prep_cold(path=p):
                        xds_cli.warmup(path, evict=True)
                        drop_os_caches()
                        return xds_cli.open(path, "rb", buffering=0)
                    row_cold = measure_series(
                        lambda f, s=sz: f.pread_device(dev_buf, length=s, file_offset=0, buf_offset=0),
                        sz, cold_reps,
                        prep_fn=prep_cold,
                        cleanup_fn=lambda f: f.close(),
                        daemon_pids=xds_pids,
                        expect_daemon=True,
                    )
                    results["jfs_xds_cold"][label] = row_cold
                    print(f"  xDS COLD {label}: {row_cold['gib_per_s']:.3f} GiB/s "
                          f"(med={row_cold['median_s']*1e3:.2f} ms, p95={row_cold['p95_s']*1e3:.2f} ms, "
                          f"cli={row_cold['client_cpu_pct']:.0f}% svc={row_cold['service_cpu_pct']:.0f}%)", flush=True)

                    # Warm: explicitly verify 100% cache hit residency before timing!
                    with xds_cli.open(p, "rb", buffering=0) as f:
                        assert f.pread_device(dev_buf, length=sz, file_offset=0, buf_offset=0) == sz
                        wchk = xds_cli.warmup(p, check=True)
                        assert wchk.get("Locations", {}).get(f"xds:{service}", 0) == sz, f"warm check failed for {p}: {wchk}"
                        row = measure_series(
                            lambda: f.pread_device(dev_buf, length=sz, file_offset=0, buf_offset=0),
                            sz, warm_reps, daemon_pids=xds_pids, expect_daemon=True,
                        )
                    results["jfs_xds_warm"][label] = row
                    print(f"  xDS WARM {label}: {row['gib_per_s']:.3f} GiB/s "
                          f"(med={row['median_s']*1e3:.2f} ms, p95={row['p95_s']*1e3:.2f} ms, p99={row['p99_s']*1e3:.2f} ms, "
                          f"cli={row['client_cpu_pct']:.0f}% svc={row['service_cpu_pct']:.0f}%)", flush=True)

                # Multi-block batch: 64 x 4 MiB across 16 files
                blk_files = [xds_cli.open(f"/bench/blk_{i}.bin", "rb", buffering=0) for i in range(16)]
                try:
                    batch_reqs = []
                    for idx in range(64):
                        fi = idx % 16
                        foff = (idx // 16) * (4 << 20)
                        batch_reqs.append((blk_files[fi], foff, dev_buf, idx * (4 << 20), 4 << 20))
                    assert xds_cli.pread_device_batch(batch_reqs) == [4 << 20] * 64
                    for i in range(16):
                        bchk = xds_cli.warmup(f"/bench/blk_{i}.bin", check=True)
                        assert bchk.get("Locations", {}).get(f"xds:{service}", 0) == (16 << 20), f"blk_{i} not warm: {bchk}"
                    row = measure_series(lambda: xds_cli.pread_device_batch(batch_reqs), 256 << 20, 20,
                                         daemon_pids=xds_pids, expect_daemon=True)
                    results["jfs_xds_warm"]["batch_64x4M"] = row
                    print(f"  xDS WARM batch_64x4M: {row['gib_per_s']:.3f} GiB/s "
                          f"(med={row['median_s']*1e3:.2f} ms, p95={row['p95_s']*1e3:.2f} ms, "
                          f"cli={row['client_cpu_pct']:.0f}% svc={row['service_cpu_pct']:.0f}%)", flush=True)
                finally:
                    for bf in blk_files:
                        bf.close()

                # Small random batch: 256 x 64 KiB and 256 x 256 KiB (from warm /bench/seq_256M.bin)
                with xds_cli.open("/bench/seq_256M.bin", "rb", buffering=0) as f256:
                    assert f256.pread_device(dev_buf, length=256 << 20, file_offset=0, buf_offset=0) == (256 << 20)
                    rchk = xds_cli.warmup("/bench/seq_256M.bin", check=True)
                    assert rchk.get("Locations", {}).get(f"xds:{service}", 0) == (256 << 20), f"seq_256M not warm: {rchk}"
                    for name, offs, bsz in [
                        ("rand_256x64K", rand64k_offs, 64 << 10),
                        ("rand_256x256K", rand256k_offs, 256 << 10),
                    ]:
                        reqs = [(f256, off, dev_buf, i * bsz, bsz) for i, off in enumerate(offs)]
                        assert xds_cli.pread_device_batch(reqs) == [bsz] * len(offs)
                        row = measure_series(lambda r=reqs: xds_cli.pread_device_batch(r), len(offs) * bsz, 30,
                                             daemon_pids=xds_pids, expect_daemon=True)
                        row["iops"] = round(len(offs) / row["median_s"], 1)
                        results["jfs_xds_warm"][name] = row
                        print(f"  xDS WARM {name}: {row['gib_per_s']:.3f} GiB/s "
                              f"({row['iops']:.0f} IOPS, med={row['median_s']*1e3:.2f} ms, p95={row['p95_s']*1e3:.2f} ms, "
                              f"cli={row['client_cpu_pct']:.0f}% svc={row['service_cpu_pct']:.0f}%)", flush=True)
        finally:
            xds_cli.close(terminate=True)

        # -------------------------------------------------------------------
        # Group B & B+: Baseline 3 (SDK Sync Pinned) & Baseline 4 (Fair 8-Thread Pipelined Async Pinned)
        # -------------------------------------------------------------------
        print("\n=== Benchmarking: Baseline 3 (SDK Sync Pinned) & Baseline 4 (8-Thread Pipelined Async Pinned) ===", flush=True)
        os.makedirs(sdk_cache_dir, exist_ok=True)
        sdk_cli = juicefs.Client(
            name="jfs-xds-test",
            meta=meta_url,
            cache_dir=sdk_cache_dir,
            cache_size="16384M",
            no_usage_report=True,
            open_cache="300s",
        )
        try:
            print("  warming SDK diskCache on PM1743...", flush=True)
            sdk_cli.warmup("/bench", threads=8)
            sync_ext4_mount("/mnt/jfs-ext4-data")
            results["baseline3_sdk_pinned"] = {}
            results["baseline4_sdk_pipelined_async"] = {}

            def sdk_pread_raw(fd: int, buf_ptr: int, file_off: int, length: int):
                done = 0
                tid = juicefs.juicefs._tid()
                while done < length:
                    chunk = min(length - done, 1 << 30)
                    n = sdk_cli.lib.jfs_pread(
                        C.c_int64(tid), C.c_int32(fd), C.c_void_p(buf_ptr + done),
                        C.c_int32(chunk), C.c_int64(file_off + done)
                    )
                    if n <= 0:
                        break
                    done += n
                assert done == length

            def sdk_pread_to_gpu(fobj, file_off: int, dst_vram_off: int, length: int):
                sdk_pread_raw(fobj._file.fd, pinned_ptr, file_off, length)
                gpu.htod_ptr(vram_ptr + dst_vram_off, pinned_ptr, length)
                gpu.sync()

            def cleanup_sdk_file(f):
                f.close()
                time.sleep(1.05)

            # --- Baseline 3: Naive single-thread sync SDK + Pinned ---
            for label, sz, reps in [("seq_64M", 64 << 20, 7), ("seq_256M", 256 << 20, 7), ("seq_1G", 1 << 30, 5)]:
                p = f"/bench/{label}.bin"
                def prep_sdk(path=p):
                    drop_os_caches()
                    return sdk_cli.open(path, "rb", buffering=0)
                row = measure_series(
                    lambda f, s=sz: sdk_pread_to_gpu(f, 0, 0, s),
                    sz, reps, prep_fn=prep_sdk, cleanup_fn=cleanup_sdk_file,
                )
                results["baseline3_sdk_pinned"][label] = row
                print(f"  SDK+Pinned(Sync) {label}: {row['gib_per_s']:.3f} GiB/s "
                      f"(med={row['median_s']*1e3:.2f} ms, cpu={row['total_cpu_pct']:.0f}%)", flush=True)

            def prep_sdk_blk():
                drop_os_caches()
                return [sdk_cli.open(f"/bench/blk_{i}.bin", "rb", buffering=0) for i in range(16)]
            def cleanup_sdk_blk(files):
                for bf in files:
                    bf.close()
                time.sleep(1.05)
            def sdk_batch(blk_files):
                for idx in range(64):
                    fi = idx % 16
                    foff = (idx // 16) * (4 << 20)
                    sdk_pread_to_gpu(blk_files[fi], foff, idx * (4 << 20), 4 << 20)
            row = measure_series(sdk_batch, 256 << 20, 5, prep_fn=prep_sdk_blk, cleanup_fn=cleanup_sdk_blk)
            results["baseline3_sdk_pinned"]["batch_64x4M"] = row
            print(f"  SDK+Pinned(Sync) batch_64x4M: {row['gib_per_s']:.3f} GiB/s (med={row['median_s']*1e3:.2f} ms)", flush=True)

            for name, offs, bsz in [
                ("rand_256x64K", rand64k_offs, 64 << 10),
                ("rand_256x256K", rand256k_offs, 256 << 10),
            ]:
                def prep_sdk_256():
                    drop_os_caches()
                    return sdk_cli.open("/bench/seq_256M.bin", "rb", buffering=0)
                def sdk_rand(f256, o=offs, b=bsz):
                    for i, off in enumerate(o):
                        sdk_pread_to_gpu(f256, off, i * b, b)
                row = measure_series(sdk_rand, len(offs) * bsz, 5, prep_fn=prep_sdk_256, cleanup_fn=cleanup_sdk_file)
                row["iops"] = round(len(offs) / row["median_s"], 1)
                results["baseline3_sdk_pinned"][name] = row
                print(f"  SDK+Pinned(Sync) {name}: {row['gib_per_s']:.3f} GiB/s "
                      f"({row['iops']:.0f} IOPS, med={row['median_s']*1e3:.2f} ms)", flush=True)

            # --- Baseline 4: Strong Fair Baseline (8 Worker Threads + Per-Slot Event Double-Buffered Async Pinned H2D) ---
            print("\n=== Benchmarking: Baseline 4 (Fair 8-Thread Per-Slot Event Double-Buffered Async Pinned H2D) ===", flush=True)
            n_workers = 8
            streams = [gpu.create_stream() for _ in range(n_workers)]
            # Two CUDA Events per worker (one per pinned buffer slot) so reusing slot k&1 waits ONLY
            # for copy k-2 while copy k-1 continues overlapping with sdk_pread_raw!
            slot_events = [(gpu.create_event(), gpu.create_event()) for _ in range(n_workers)]
            pipe_blk = 8 << 20
            try:
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    # Sequential 64M, 256M, 1G: 8 threads reading disjoint 8 MiB stripes with per-slot event overlap
                    for label, sz, reps in [("seq_64M", 64 << 20, 7), ("seq_256M", 256 << 20, 7), ("seq_1G", 1 << 30, 5)]:
                        p = f"/bench/{label}.bin"
                        def prep_sdk_multi(path=p):
                            drop_os_caches()
                            return [sdk_cli.open(path, "rb", buffering=0) for _ in range(n_workers)]
                        def cleanup_sdk_multi(fs_list):
                            for f in fs_list:
                                f.close()
                            time.sleep(1.05)
                        def sdk_seq_pipelined(fs_list, total_sz=sz):
                            per_w = total_sz // n_workers
                            def worker(wid):
                                gpu.set_current()
                                st = streams[wid]
                                evs = slot_events[wid]
                                fd = fs_list[wid]._file.fd
                                base_off = wid * per_w
                                buf_a = pinned_ptr + (wid * 2) * pipe_blk
                                buf_b = buf_a + pipe_blk
                                bufs = (buf_a, buf_b)
                                pos = 0
                                idx = 0
                                while pos < per_w:
                                    take = min(pipe_blk, per_w - pos)
                                    slot = idx & 1
                                    if idx >= 2:
                                        gpu.event_sync(evs[slot])
                                    sdk_pread_raw(fd, bufs[slot], base_off + pos, take)
                                    gpu.htod_async(vram_ptr + base_off + pos, bufs[slot], take, st)
                                    gpu.event_record(evs[slot], st)
                                    pos += take
                                    idx += 1
                                gpu.stream_sync(st)
                            futs = [pool.submit(worker, w) for w in range(n_workers)]
                            for ft in futs:
                                ft.result()
                        row = measure_series(sdk_seq_pipelined, sz, reps, prep_fn=prep_sdk_multi, cleanup_fn=cleanup_sdk_multi)
                        results["baseline4_sdk_pipelined_async"][label] = row
                        print(f"  SDK+AsyncPipe(8T) {label}: {row['gib_per_s']:.3f} GiB/s "
                              f"(med={row['median_s']*1e3:.2f} ms, cpu={row['total_cpu_pct']:.0f}%)", flush=True)

                    # Multi-block batch 64x4M: 8 concurrent workers reading across 16 files + per-slot event async H2D
                    def sdk_batch_pipelined(blk_files):
                        def worker(wid):
                            gpu.set_current()
                            st = streams[wid]
                            evs = slot_events[wid]
                            buf_a = pinned_ptr + (wid * 2) * pipe_blk
                            buf_b = buf_a + pipe_blk
                            bufs = (buf_a, buf_b)
                            for k, idx in enumerate(range(wid, 64, n_workers)):
                                fi = idx % 16
                                foff = (idx // 16) * (4 << 20)
                                slot = k & 1
                                if k >= 2:
                                    gpu.event_sync(evs[slot])
                                sdk_pread_raw(blk_files[fi]._file.fd, bufs[slot], foff, 4 << 20)
                                gpu.htod_async(vram_ptr + idx * (4 << 20), bufs[slot], 4 << 20, st)
                                gpu.event_record(evs[slot], st)
                            gpu.stream_sync(st)
                        futs = [pool.submit(worker, w) for w in range(n_workers)]
                        for ft in futs:
                            ft.result()
                    row = measure_series(sdk_batch_pipelined, 256 << 20, 7, prep_fn=prep_sdk_blk, cleanup_fn=cleanup_sdk_blk)
                    results["baseline4_sdk_pipelined_async"]["batch_64x4M"] = row
                    print(f"  SDK+AsyncPipe(8T) batch_64x4M: {row['gib_per_s']:.3f} GiB/s "
                          f"(med={row['median_s']*1e3:.2f} ms, cpu={row['total_cpu_pct']:.0f}%)", flush=True)

                    # Random 256x64K & 256x256K: 8 concurrent workers with independent handles + per-slot event async H2D
                    for name, offs, bsz in [
                        ("rand_256x64K", rand64k_offs, 64 << 10),
                        ("rand_256x256K", rand256k_offs, 256 << 10),
                    ]:
                        def prep_sdk_rand_multi():
                            drop_os_caches()
                            return [sdk_cli.open("/bench/seq_256M.bin", "rb", buffering=0) for _ in range(n_workers)]
                        def sdk_rand_pipelined(fs_list, o=offs, b=bsz):
                            def worker(wid):
                                gpu.set_current()
                                st = streams[wid]
                                evs = slot_events[wid]
                                fd = fs_list[wid]._file.fd
                                buf_a = pinned_ptr + (wid * 2) * pipe_blk
                                buf_b = buf_a + pipe_blk
                                bufs = (buf_a, buf_b)
                                for k, i in enumerate(range(wid, len(o), n_workers)):
                                    slot = k & 1
                                    if k >= 2:
                                        gpu.event_sync(evs[slot])
                                    sdk_pread_raw(fd, bufs[slot], o[i], b)
                                    gpu.htod_async(vram_ptr + i * b, bufs[slot], b, st)
                                    gpu.event_record(evs[slot], st)
                                gpu.stream_sync(st)
                            futs = [pool.submit(worker, w) for w in range(n_workers)]
                            for ft in futs:
                                ft.result()
                        row = measure_series(sdk_rand_pipelined, len(offs) * bsz, 7,
                                             prep_fn=prep_sdk_rand_multi, cleanup_fn=cleanup_sdk_multi)
                        row["iops"] = round(len(offs) / row["median_s"], 1)
                        results["baseline4_sdk_pipelined_async"][name] = row
                        print(f"  SDK+AsyncPipe(8T) {name}: {row['gib_per_s']:.3f} GiB/s "
                              f"({row['iops']:.0f} IOPS, med={row['median_s']*1e3:.2f} ms, cpu={row['total_cpu_pct']:.0f}%)", flush=True)
            finally:
                for ev0, ev1 in slot_events:
                    gpu.destroy_event(ev0)
                    gpu.destroy_event(ev1)
                for st in streams:
                    gpu.destroy_stream(st)
        finally:
            sdk_cli.close(terminate=True)

        # -------------------------------------------------------------------
        # Group C & D: Baseline 1 (FUSE + Pageable H2D) & Baseline 2 (FUSE + Pinned H2D)
        # -------------------------------------------------------------------
        if fuse_mp and os.path.isdir(os.path.join(fuse_mp, "bench")):
            print("\n  warming FUSE diskCache on PM1743...", flush=True)
            subprocess.run(
                [str(REPO_ROOT / "juicefs"), "warmup", "-p", "8", os.path.join(fuse_mp, "bench")],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            sync_ext4_mount("/mnt/jfs-ext4-data")
            for bname, hptr in [
                ("baseline1_fuse_pageable", pageable_ptr),
                ("baseline2_fuse_pinned", pinned_ptr),
            ]:
                print(f"\n=== Benchmarking: {bname} ===", flush=True)
                results[bname] = {}

                def fuse_pread_to_gpu(fd: int, file_off: int, dst_vram_off: int, length: int, buf_p: int = hptr):
                    n = pread_full(fd, buf_p, length, file_off)
                    assert n == length, f"short pread {n} != {length}"
                    gpu.htod_ptr(vram_ptr + dst_vram_off, buf_p, n)
                    gpu.sync()

                def cleanup_fuse_fd(fd):
                    os.close(fd)
                    time.sleep(0.05)

                for label, sz, reps in [("seq_64M", 64 << 20, 7), ("seq_256M", 256 << 20, 7), ("seq_1G", 1 << 30, 5)]:
                    fpath = os.path.join(fuse_mp, "bench", f"{label}.bin")
                    def prep_fuse(p=fpath):
                        fd = os.open(p, os.O_RDONLY)
                        drop_os_caches((fd,))
                        return fd
                    row = measure_series(
                        lambda fd, s=sz: fuse_pread_to_gpu(fd, 0, 0, s),
                        sz, reps,
                        prep_fn=prep_fuse,
                        cleanup_fn=cleanup_fuse_fd,
                        daemon_pids=fuse_pids,
                    )
                    results[bname][label] = row
                    print(f"  {bname} {label}: {row['gib_per_s']:.3f} GiB/s "
                          f"(med={row['median_s']*1e3:.2f} ms, cli={row['client_cpu_pct']:.0f}% svc={row['service_cpu_pct']:.0f}%)", flush=True)

                def prep_fuse_blk():
                    fds = [os.open(os.path.join(fuse_mp, "bench", f"blk_{i}.bin"), os.O_RDONLY) for i in range(16)]
                    drop_os_caches(fds)
                    return fds
                def cleanup_fuse_blk(fds):
                    for fd in fds:
                        os.close(fd)
                    time.sleep(0.05)
                def fuse_batch(blk_fds):
                    for idx in range(64):
                        fi = idx % 16
                        foff = (idx // 16) * (4 << 20)
                        fuse_pread_to_gpu(blk_fds[fi], foff, idx * (4 << 20), 4 << 20)
                row = measure_series(fuse_batch, 256 << 20, 5, prep_fn=prep_fuse_blk, cleanup_fn=cleanup_fuse_blk, daemon_pids=fuse_pids)
                results[bname]["batch_64x4M"] = row
                print(f"  {bname} batch_64x4M: {row['gib_per_s']:.3f} GiB/s (med={row['median_s']*1e3:.2f} ms)", flush=True)

                fpath256 = os.path.join(fuse_mp, "bench", "seq_256M.bin")
                for name, offs, bsz in [
                    ("rand_256x64K", rand64k_offs, 64 << 10),
                    ("rand_256x256K", rand256k_offs, 256 << 10),
                ]:
                    def prep_fuse_256():
                        fd = os.open(fpath256, os.O_RDONLY)
                        drop_os_caches((fd,))
                        return fd
                    def fuse_rand(fd256, o=offs, b=bsz):
                        for i, off in enumerate(o):
                            fuse_pread_to_gpu(fd256, off, i * b, b)
                    row = measure_series(fuse_rand, len(offs) * bsz, 5, prep_fn=prep_fuse_256, cleanup_fn=cleanup_fuse_fd, daemon_pids=fuse_pids)
                    row["iops"] = round(len(offs) / row["median_s"], 1)
                    results[bname][name] = row
                    print(f"  {bname} {name}: {row['gib_per_s']:.3f} GiB/s "
                          f"({row['iops']:.0f} IOPS, med={row['median_s']*1e3:.2f} ms)", flush=True)

            # Reference: Warm OS Page Cache FUSE + Pinned H2D (DRAM-to-VRAM upper bound, not NVMe)
            print("\n=== Reference: FUSE + Pinned H2D (Warm OS Page Cache / DRAM) ===", flush=True)
            results["ref_fuse_pinned_pagecache"] = {}
            fd256 = os.open(os.path.join(fuse_mp, "bench", "seq_256M.bin"), os.O_RDONLY)
            try:
                pread_full(fd256, pinned_ptr, 256 << 20, 0)
                row = measure_series(lambda: (pread_full(fd256, pinned_ptr, 256 << 20, 0),
                                              gpu.htod_ptr(vram_ptr, pinned_ptr, 256 << 20), gpu.sync()),
                                     256 << 20, 10, daemon_pids=fuse_pids)
                results["ref_fuse_pinned_pagecache"]["seq_256M"] = row
                print(f"  Ref FUSE+Pinned(PageCache) seq_256M: {row['gib_per_s']:.3f} GiB/s", flush=True)
            finally:
                os.close(fd256)

    finally:
        libc.free(C.c_void_p(pageable_ptr))
        gpu.free_pinned(pinned_ptr)
        gpu.free(vram_ptr)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=7)
    ap.add_argument("--service", default="jfs_xds")
    ap.add_argument("--meta", default="sqlite3:///mnt/jfs-ext4-data/meta.db")
    ap.add_argument("--meta-lz4", default="sqlite3:///mnt/jfs-ext4-data/meta-lz4.db")
    ap.add_argument("--fuse-mp", default="/mnt/jfs-fuse-mp")
    ap.add_argument("--sdk-cache-dir", default="/mnt/jfs-ext4-data/sdk-cache")
    ap.add_argument("--mode", choices=["correctness", "bench", "all"], default="all")
    ap.add_argument("--xds-setup-json", default="/mnt/jfs-ext4-data/jfs_xds_setup.json")
    ap.add_argument("--out", default="/mnt/jfs-ext4-data/bench_results.json")
    ap.add_argument("--sudo-pass-env", default="JFS_BENCH_SUDO_PASS")
    args = ap.parse_args()

    # Pin test client to NUMA 1 CPUs 34..47 (leaving 32..33 exclusively to xds_service).
    os.sched_setaffinity(0, set(range(34, 48)))

    env_meta = {"xds_queue_depth": 64, "block_size_mb": 4, "compress": "none"}
    if args.xds_setup_json and os.path.isfile(args.xds_setup_json):
        try:
            env_meta["xds_setup"] = json.loads(Path(args.xds_setup_json).read_text())
        except Exception:
            pass

    gpu = CudaGPU(args.gpu)
    print(f"Target GPU {args.gpu}: {gpu.name} (PCIe {gpu.bdf})", flush=True)
    report = {
        "gpu_index": args.gpu,
        "gpu_name": gpu.name,
        "gpu_bdf": gpu.bdf,
        "service": args.service,
        "env": env_meta,
        "checks": [],
        "benchmarks": {},
    }
    try:
        if args.mode in ("correctness", "all"):
            report["checks"] = run_correctness(gpu, args.meta, args.meta_lz4, args.service)
        if args.mode in ("bench", "all"):
            sudo_pass = os.environ.get(args.sudo_pass_env, "")
            report["benchmarks"] = run_benchmarks(gpu, args.meta, args.service, args.fuse_mp, args.sdk_cache_dir, sudo_pass)
    finally:
        gpu.close()

    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nReport saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
