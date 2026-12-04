# JuiceFS, Copyright 2026 Juicedata, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PyTorch DCP ``StorageReader`` accelerated by JuiceFS xDS P2P DMA (1-line replacement)."""

import collections
from concurrent.futures import Future
import errno
import io
import pickle
import posixpath
import struct
import sys
import time
import zipfile

from .xds_runtime import (
    DEFAULT_BULK_ARENA_BYTES,
    DeviceArena,
    align_up,
    client_io_unit,
    env_arena_bytes,
    exec_fill_batch,
    import_torch,
    is_accelerator_device,
    plan_aligned_fills,
    resolve_client_and_path,
    sync_device,
    view_u8_as_tensor,
)

_ZIP_LFH_SIG = 0x04034B50
_ZIP_LFH = struct.Struct("<IHHHHHIIIHH")


class _BoundedFileView(io.RawIOBase):
    """Minimal seekable slice view over ``[base, base + length)`` for ZIP header parsing."""

    def __init__(self, fobj, base: int, length: int):
        self._fh, self._base, self._len, self._pos = fobj, int(base), int(length), 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        pos = offset if whence == io.SEEK_SET else (self._pos + offset if whence == io.SEEK_CUR else self._len + offset)
        if pos < 0:
            raise OSError(errno.EINVAL, "negative seek position")
        self._pos = pos
        return pos

    def read(self, size: int = -1) -> bytes:
        rem = self._len - self._pos
        if rem <= 0:
            return b""
        want = rem if (size is None or size < 0) else min(size, rem)
        self._fh.seek(self._base + self._pos)
        chunks, left = [], want
        while left > 0:
            data = self._fh.read(left)
            if not data:
                break
            chunks.append(data)
            left -= len(data)
        out = chunks[0] if len(chunks) == 1 else b"".join(chunks)
        self._pos += len(out)
        return out


def _storage_dtypes(torch):
    m = {
        "FloatStorage": torch.float32, "DoubleStorage": torch.float64,
        "HalfStorage": torch.float16, "BFloat16Storage": torch.bfloat16,
        "ByteStorage": torch.uint8, "CharStorage": torch.int8,
        "ShortStorage": torch.int16, "IntStorage": torch.int32,
        "LongStorage": torch.int64, "BoolStorage": torch.bool,
    }
    for attr in ("float8_e4m3fn", "float8_e5m2", "uint16", "uint32", "uint64"):
        if hasattr(torch, attr):
            m[attr] = getattr(torch, attr)
    return m


def _parse_torch_save_zip_header(fobj, item_offset: int, item_length: int, torch):
    """Locate uncompressed raw tensor bytes in a ``torch.save`` ZIP entry without reading payload."""
    if item_length < 22:
        return None
    dtypes = _storage_dtypes(torch)
    try:
        zf = zipfile.ZipFile(_BoundedFileView(fobj, item_offset, item_length), mode="r")
    except (zipfile.BadZipFile, OSError):
        return None

    with zf:
        names = zf.namelist()
        pkl_name = next((n for n in names if n.endswith("/data.pkl") or n == "data.pkl"), None)
        if pkl_name is None:
            return None
        prefix = pkl_name[: -len("data.pkl")]
        bo_name = prefix + "byteorder"
        if bo_name in names and zf.read(bo_name).decode("ascii", errors="ignore").strip() not in ("", sys.byteorder):
            return None

        def _rebuild_v2(st, soff, size, stride, *_rest):
            return (st[0], int(soff), tuple(int(d) for d in size), tuple(int(s) for s in stride), dtypes[st[1]])

        def _rebuild_v3(st, soff, size, stride, _rg, _bh, dt, *_rest):
            return (st[0], int(soff), tuple(int(d) for d in size), tuple(int(s) for s in stride), dtypes[dt] if isinstance(dt, str) else dt)

        class _HeaderUnpickler(pickle.Unpickler):
            def find_class(self, mod, name):
                if mod == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                    return _rebuild_v2
                if mod == "torch._utils" and name == "_rebuild_tensor_v3":
                    return _rebuild_v3
                if mod == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                if mod in ("torch", "torch.storage") and (name == "UntypedStorage" or name in dtypes):
                    return name
                raise pickle.UnpicklingError(f"unsupported global {mod}.{name}")

            def persistent_load(self, pid):
                if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
                    return (str(pid[2]), str(pid[1]))
                raise pickle.UnpicklingError(f"unsupported persistent id {pid!r}")

        try:
            key, storage_off, size, stride, dtype = _HeaderUnpickler(io.BytesIO(zf.read(pkl_name))).load()
            zinfo = zf.getinfo(f"{prefix}data/{key}")
        except Exception:
            return None

        if zinfo.compress_type != zipfile.ZIP_STORED:
            return None
        lfh_off = item_offset + zinfo.header_offset
        fobj.seek(lfh_off)
        lfh = fobj.read(_ZIP_LFH.size)
        if len(lfh) != _ZIP_LFH.size:
            return None
        sig, _, _, comp, _, _, _, _, _, fname_len, extra_len = _ZIP_LFH.unpack(lfh)
        if sig != _ZIP_LFH_SIG or comp != zipfile.ZIP_STORED:
            return None
        return lfh_off + _ZIP_LFH.size + fname_len + extra_len, int(zinfo.file_size), dtype, storage_off, size, stride


def _slice_byte_span(abs_off, data_nbytes, dtype, storage_off, size, stride, req_offs, req_lens):
    if len(req_offs) != len(size) or len(req_lens) != len(size) or any(s < 0 for s in stride):
        return None
    if any(int(l) == 0 for l in req_lens):
        return abs_off, 0
    if any(o < 0 or l < 0 or o + l > d for o, l, d in zip(req_offs, req_lens, size)):
        return None
    itemsize = int(dtype.itemsize)
    lo = storage_off + sum(int(o) * int(s) for o, s in zip(req_offs, stride))
    hi = storage_off + sum((int(o) + int(l) - 1) * int(s) for o, l, s in zip(req_offs, req_lens, stride))
    if lo < 0 or (hi + 1) * itemsize > data_nbytes:
        return None
    return abs_off + lo * itemsize, (hi - lo + 1) * itemsize


def _dcp_base_class():
    try:
        from torch.distributed.checkpoint.filesystem import FileSystemReader
        return FileSystemReader
    except ImportError:
        class _FallbackBase:
            def __init__(self, path, *args, **kwargs):
                self.path = path
                self.storage_data = {}
        return _FallbackBase


class JuiceFSXDSStorageReader(_dcp_base_class()):
    """Drop-in 1-line replacement for ``torch.distributed.checkpoint.FileSystemReader``."""

    def __init__(self, path, *, arena_size=None, _extension_registry=None, _torch=None, **resolve_kw):
        try:
            super().__init__(path, _extension_registry=_extension_registry)
        except TypeError:
            super().__init__(path)
        self._arena_size = int(arena_size) if arena_size is not None else env_arena_bytes(DEFAULT_BULK_ARENA_BYTES)
        self._torch_override = _torch
        self._resolve_kw = resolve_kw
        self.last_stats: dict = {}

    def read_data(self, plan, planner) -> Future:
        torch = import_torch(self._torch_override)
        t0 = time.perf_counter()
        resolved = resolve_client_and_path(self.path, strict=False, **self._resolve_kw)
        if resolved is None:
            return super().read_data(plan, planner)

        cli, jfs_root = resolved
        io_unit = client_io_unit(cli)
        try:
            from torch.distributed.checkpoint.planner import LoadItemType
            byte_io_type = LoadItemType.BYTE_IO
        except ImportError:
            byte_io_type = "BYTE_IO"

        gpu_by_dev, fallback_items, open_files = {}, [], {}
        try:
            for req in plan.items:
                md = self.storage_data[req.storage_index]
                if req.type == byte_io_type or getattr(md, "transform_descriptors", None):
                    fallback_items.append(req)
                    continue
                target = planner.resolve_tensor(req).detach()
                if not is_accelerator_device(torch, target.device):
                    fallback_items.append(req)
                    continue

                rel = md.relative_path
                fh = open_files.get(rel)
                if fh is None:
                    fh = cli.open(posixpath.join(jfs_root.rstrip("/") or "/", rel.lstrip("/")), "rb")
                    open_files[rel] = fh

                parsed = _parse_torch_save_zip_header(fh, md.offset, md.length, torch)
                span = _slice_byte_span(*parsed, req.storage_offsets, req.lengths) if parsed else None
                if span is None:
                    fallback_items.append(req)
                    continue

                read_off, read_nbytes = span
                _, _, dtype, _, _, stride = parsed
                exp_shape = tuple(int(l) for l in req.lengths)
                if tuple(target.size()) != exp_shape:
                    raise AssertionError(f"req {req.storage_index} size mismatch {tuple(target.size())} vs {exp_shape}")
                if read_nbytes == 0:
                    planner.commit_tensor(req, target)
                    continue

                dev = target.device
                gpu_by_dev.setdefault(str(dev), (dev, {}))[1].setdefault(rel, []).append(
                    (read_off, read_nbytes, (req, target, dtype, exp_shape, stride))
                )

            dma_s, total_bytes, xds_items, batch_calls, dma_calls = 0.0, 0, 0, 0, 0
            root_prefix = jfs_root.rstrip("/") or "/"
            open_rel = lambda rel: cli.open(posixpath.join(root_prefix, rel.lstrip("/")), "rb")
            for dev, rel_map in gpu_by_dev.values():
                rel_list = list(rel_map)
                file_spans = [(i, rel_map[rp]) for i, rp in enumerate(rel_list)]
                max_win = max(align_up(o + l, io_unit) - (o & ~(io_unit - 1)) for _, sps in file_spans for o, l, _ in sps)
                upper = sum(align_up(o + l, io_unit) - (o & ~(io_unit - 1)) for _, sps in file_spans for o, l, _ in sps)
                arena_bytes = align_up(max(min(max(self._arena_size, max_win), upper), max_win), io_unit)
                fills = plan_aligned_fills(file_spans, io_unit, arena_bytes, max_gap_units=4)

                with DeviceArena(cli, dev, arena_bytes, _torch=torch) as arena:
                    for fidx, windows in enumerate(fills):
                        if fidx > 0:
                            sync_device(torch, dev)
                        td0 = time.perf_counter()
                        exec_fill_batch(cli, open_files, open_rel, arena.dev_buf,
                                        [(rel_list[fi], ao, bo, wl, its) for fi, ao, bo, wl, its in windows])
                        dma_s += time.perf_counter() - td0
                        batch_calls += 1
                        dma_calls += len(windows)
                        for _fi, _ao, buf_off, _wl, items in windows:
                            for rel_off, nbytes, (req, target, dtype, exp_shape, stride) in items:
                                src = view_u8_as_tensor(arena.slab.narrow(0, buf_off + rel_off, nbytes), exp_shape, dtype, strides=stride)
                                target.copy_(src)
                                planner.commit_tensor(req, target)
                                total_bytes += nbytes
                                xds_items += 1
        finally:
            for fh in open_files.values():
                try:
                    fh.close()
                except Exception:
                    pass

        if fallback_items:
            try:
                from torch.distributed.checkpoint.planner import LoadPlan
                sub_plan = LoadPlan(items=fallback_items, storage_data=getattr(plan, "storage_data", None))
            except ImportError:
                sub_plan = type(plan)(fallback_items)
            sub_fut = super().read_data(sub_plan, planner)
            (sub_fut.wait() if hasattr(sub_fut, "wait") else sub_fut.result())

        elapsed = time.perf_counter() - t0
        gib = total_bytes / (1024 ** 3)
        self.last_stats = {
            "xds_items": xds_items, "fallback_items": len(fallback_items),
            "xds_bytes": total_bytes, "xds_gib": round(gib, 3),
            "num_batch_calls": batch_calls, "num_dma_calls": dma_calls,
            "dma_s": round(dma_s, 4), "elapsed_s": round(elapsed, 4),
            "dma_gib_per_s": round(gib / dma_s, 3) if dma_s > 0 else 0.0,
            "effective_gib_per_s": round(gib / elapsed, 3) if elapsed > 0 else 0.0,
        }
        tfut = getattr(torch, "futures", None)
        fut = tfut.Future() if (tfut is not None and hasattr(tfut, "Future")) else Future()
        fut.set_result(None)
        return fut
