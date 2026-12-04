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

"""Safetensors xDS P2P DMA loader and opt-in safe_open / load_file adapter."""

import contextlib
import json
import math
import posixpath
import stat
import struct
import sys
import threading
import time

from .xds_runtime import (
    DEFAULT_BULK_ARENA_BYTES,
    DEFAULT_SHARED_ARENA_BYTES,
    DeviceArena,
    align_up,
    client_io_unit,
    env_arena_bytes,
    exec_fill_batch,
    get_shared_arena,
    import_torch,
    is_accelerator_device,
    plan_aligned_fills,
    resolve_client_and_path,
    resolve_torch_device,
    sync_device,
    view_u8_as_tensor,
)

_MAX_HEADER_BYTES = 100 * 1024 * 1024


def _dtype_map(torch):
    m = {
        "BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8,
        "I16": torch.int16, "I32": torch.int32, "I64": torch.int64,
        "F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "F64": torch.float64,
    }
    for key, attr in (("U16", "uint16"), ("U32", "uint32"), ("U64", "uint64"),
                      ("F8_E4M3", "float8_e4m3fn"), ("F8_E5M2", "float8_e5m2")):
        if hasattr(torch, attr):
            m[key] = getattr(torch, attr)
    return m


def _read_exact(fobj, n: int) -> bytes:
    chunks, rem = [], n
    while rem > 0:
        data = fobj.read(rem)
        if not data:
            raise EOFError(f"unexpected EOF reading safetensors header (short by {rem} B)")
        chunks.append(data)
        rem -= len(data)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _parse_header(fobj, path: str, dtypes: dict):
    hdr_len = struct.unpack("<Q", _read_exact(fobj, 8))[0]
    if hdr_len == 0 or hdr_len > _MAX_HEADER_BYTES:
        raise ValueError(f"invalid safetensors header length {hdr_len} in {path}")
    header = json.loads(_read_exact(fobj, hdr_len))
    data_base = 8 + hdr_len
    meta = header.get("__metadata__")
    meta = meta if isinstance(meta, dict) else None

    tensors = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dt_str = info["dtype"]
        if dt_str not in dtypes:
            raise ValueError(f"unsupported dtype {dt_str!r} for {name} in {path}")
        s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        if s < 0 or e < s:
            raise ValueError(f"invalid data_offsets {[s, e]} for {name} in {path}")
        tensors.append((name, s, e, tuple(int(d) for d in info["shape"]), dt_str, dtypes[dt_str]))
    tensors.sort(key=lambda t: t[1])
    return data_base, meta, tensors


def _resolve_jfs_shards(client, path) -> list:
    if isinstance(path, (list, tuple)):
        if not path:
            raise FileNotFoundError("no safetensors shard paths provided")
        return [str(p) for p in path]
    p = str(path)
    if stat.S_ISDIR(client.stat(p).st_mode):
        base = p.rstrip("/") or "/"
        names = sorted(n for n in client.listdir(p) if n.endswith(".safetensors"))
        if not names:
            raise FileNotFoundError(f"no .safetensors files in {p!r}")
        return [posixpath.join(base, n) for n in names]
    return [p]


def iter_safetensors_device(client, path, device=None, slab_size=None, *, filter_fn=None, stats=None, _torch=None):
    """Stream ``(name, device_tensor)`` from JuiceFS safetensors via cross-file xDS batch DMA.

    Yielded non-empty tensors are views into the reusable GPU Arena valid until the next
    arena fill; callers that retain weights must copy or clone them on-device.
    """
    torch = import_torch(_torch)
    dev = resolve_torch_device(torch, device)
    if not is_accelerator_device(torch, dev):
        raise ValueError(f"iter_safetensors_device requires an accelerator device, got {dev}")
    dtypes, io_unit = _dtype_map(torch), client_io_unit(client)

    t0 = time.perf_counter()
    shard_paths = _resolve_jfs_shards(client, path)
    active_paths, file_spans, zero_tensors = [], [], []
    total_bytes = num_tensors = max_win = upper_aligned = 0

    for sp in shard_paths:
        with client.open(sp, "rb") as fh:
            data_base, _meta, tensors = _parse_header(fh, sp, dtypes)
        spans = []
        for name, s, e, shape, _ds, dtype in tensors:
            if filter_fn is not None and not filter_fn(name):
                continue
            num_tensors += 1
            nbytes = e - s
            if nbytes == 0:
                zero_tensors.append((name, shape, dtype))
                continue
            abs_s, abs_e = data_base + s, data_base + e
            max_win = max(max_win, align_up(abs_e, io_unit) - (abs_s & ~(io_unit - 1)))
            total_bytes += nbytes
            spans.append((abs_s, nbytes, (name, shape, dtype)))
        if spans:
            upper_aligned += align_up(spans[-1][0] + spans[-1][1], io_unit) - (spans[0][0] & ~(io_unit - 1)) + io_unit
            file_spans.append((len(active_paths), spans))
            active_paths.append(sp)

    for name, shape, dtype in zero_tensors:
        yield name, torch.empty(shape, dtype=dtype, device=dev)

    if not file_spans:
        if stats is not None:
            stats.update({"num_shards": len(shard_paths), "num_tensors": num_tensors, "total_weight_bytes": 0, "elapsed_s": round(time.perf_counter() - t0, 4)})
        return

    req_arena = int(slab_size) if slab_size is not None else env_arena_bytes(DEFAULT_BULK_ARENA_BYTES)
    if req_arena <= 0:
        raise ValueError("slab_size must be positive")
    arena_bytes = align_up(max(min(max(req_arena, max_win), upper_aligned), max_win), io_unit)
    fills = plan_aligned_fills(file_spans, io_unit, arena_bytes)

    last_fill = {fidx_file: i for i, wins in enumerate(fills) for (fidx_file, *_rest) in wins}
    open_files = {}
    dma_s, dma_bytes, num_dma = 0.0, 0, 0

    try:
        with DeviceArena(client, dev, arena_bytes, _torch=torch) as arena:
            for fill_i, windows in enumerate(fills):
                if fill_i > 0:
                    sync_device(torch, dev)
                td0 = time.perf_counter()
                dma_bytes += exec_fill_batch(client, open_files, lambda idx: client.open(active_paths[idx], "rb"), arena.dev_buf, windows)
                dma_s += time.perf_counter() - td0
                num_dma += len(windows)
                for sidx in [k for k in open_files if last_fill.get(k, -1) <= fill_i]:
                    try:
                        open_files.pop(sidx).close()
                    except Exception:
                        pass
                for _fidx, _ao, buf_off, _wl, items in windows:
                    for rel_off, nbytes, (name, shape, dtype) in items:
                        yield name, view_u8_as_tensor(arena.slab.narrow(0, buf_off + rel_off, nbytes), shape, dtype)
    finally:
        for fh in list(open_files.values()):
            try:
                fh.close()
            except Exception:
                pass

    if stats is not None:
        elapsed = time.perf_counter() - t0
        gib = total_bytes / (1024 ** 3)
        stats.update({
            "num_shards": len(shard_paths), "num_tensors": num_tensors,
            "total_weight_bytes": total_bytes, "total_weight_gib": round(gib, 3),
            "slab_bytes": arena_bytes, "num_batch_calls": len(fills), "num_dma_calls": num_dma,
            "dma_bytes": dma_bytes, "dma_s": round(dma_s, 4), "elapsed_s": round(elapsed, 4),
            "dma_gib_per_s": round(gib / dma_s, 3) if dma_s > 0 else 0.0,
            "effective_gib_per_s": round(gib / elapsed, 3) if elapsed > 0 else 0.0,
        })


def load_safetensors_device(client, path, device=None, slab_size=None, *, filter_fn=None, stats=None, _torch=None) -> dict:
    """Load JuiceFS safetensors file(s) into a dict of owning device tensors via xDS."""
    return {
        name: t.clone()
        for name, t in iter_safetensors_device(
            client, path, device=device, slab_size=slab_size, filter_fn=filter_fn, stats=stats, _torch=_torch
        )
    }


# ---------------------------------------------------------------------------
# Opt-in safetensors.safe_open / safetensors.torch.load_file adapter
# ---------------------------------------------------------------------------


def _normalize_slices(slices, ndim: int):
    tup = slices if isinstance(slices, tuple) else (slices,)
    out, seen_ell = [], False
    for item in tup:
        if item is Ellipsis:
            if seen_ell:
                raise IndexError("an index can only have a single ellipsis ('...')")
            seen_ell = True
            out.extend([slice(None)] * max(0, ndim - sum(1 for x in tup if x is not Ellipsis and x is not None)))
        elif item is None:
            return None
        else:
            out.append(item)
    out.extend([slice(None)] * max(0, ndim - len(out)))
    return tuple(out)


class XDSSafeSlice:
    """Drop-in ``safetensors.PySafeSlice`` backed by JuiceFS xDS P2P DMA."""

    def __init__(self, handle, start: int, end: int, shape: tuple, dtype_str: str, torch_dtype):
        self._handle, self._start, self._end = handle, start, end
        self._shape, self._dtype_str, self._dtype = shape, dtype_str, torch_dtype

    def get_shape(self) -> list:
        return list(self._shape)

    def get_dtype(self) -> str:
        return self._dtype_str

    def __getitem__(self, slices):
        torch, shape, nbytes = self._handle._torch, self._shape, self._end - self._start
        if nbytes == 0:
            return torch.empty(shape, dtype=self._dtype, device=self._handle._device)[slices]

        exp = _normalize_slices(slices, len(shape))
        if exp is not None and len(exp) == len(shape):
            if all(isinstance(x, slice) and x == slice(None) for x in exp):
                return self._handle._read_range(self._start, nbytes, shape, self._dtype)

            if len(shape) >= 1:
                dim0, rest = exp[0], exp[1:]
                rest_full = all(isinstance(x, slice) and x == slice(None) for x in rest)
                row_bytes = (math.prod(shape[1:]) if len(shape) > 1 else 1) * int(self._dtype.itemsize)

                if isinstance(dim0, int):
                    idx = dim0 + shape[0] if dim0 < 0 else dim0
                    if not (0 <= idx < shape[0]):
                        raise IndexError(f"index {dim0} out of bounds for dim 0 (size {shape[0]})")
                    t = self._handle._read_range(self._start + idx * row_bytes, row_bytes, shape[1:], self._dtype)
                    return t if (not rest or rest_full) else t[rest].clone()

                if isinstance(dim0, slice):
                    s, e, step = dim0.indices(shape[0])
                    count = len(range(s, e, step))
                    if count == 0:
                        empty = torch.empty((0,) + shape[1:], dtype=self._dtype, device=self._handle._device)
                        return empty[(slice(None),) + rest] if rest else empty
                    lo, hi = (s, e) if step == 1 else (min(s, s + (count - 1) * step), max(s, s + (count - 1) * step) + 1)
                    t = self._handle._read_range(self._start + lo * row_bytes, (hi - lo) * row_bytes, (hi - lo,) + shape[1:], self._dtype)
                    if step == 1 and rest_full:
                        return t
                    rebased = slice(None) if step == 1 else slice(s - lo, (e - lo) if (step > 0 or e >= lo) else None, step)
                    return t[(rebased,) + rest].clone()

        return self._handle._read_range(self._start, nbytes, shape, self._dtype)[slices].clone()


class XDSSafeOpen:
    """Drop-in ``safetensors.safe_open`` backed by JuiceFS xDS P2P DMA."""

    def __init__(self, client, jfs_path: str, device, *, arena_size=None, _torch=None):
        self._torch = import_torch(_torch)
        self._client, self._jfs_path = client, jfs_path
        self._device = resolve_torch_device(self._torch, device)
        self._arena_size = int(arena_size) if arena_size is not None else DEFAULT_SHARED_ARENA_BYTES
        self._lock = threading.RLock()
        self._fh = client.open(jfs_path, "rb")
        try:
            self._data_base, self._metadata, self._ordered = _parse_header(self._fh, jfs_path, _dtype_map(self._torch))
        except BaseException:
            self._fh.close()
            raise
        self._by_name = {entry[0]: entry for entry in self._ordered}
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                if self._fh is not None:
                    try:
                        self._fh.close()
                    finally:
                        self._fh = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def keys(self) -> list:
        return list(self._by_name)

    def offset_keys(self) -> list:
        return [e[0] for e in self._ordered]

    def metadata(self):
        return dict(self._metadata) if self._metadata is not None else None

    def _read_range(self, rel_start: int, nbytes: int, shape: tuple, dtype):
        if nbytes == 0:
            return self._torch.empty(shape, dtype=dtype, device=self._device)
        arena = get_shared_arena(self._client, self._device, self._arena_size, _torch=self._torch)
        with self._lock:
            if self._closed or self._fh is None:
                raise ValueError("I/O operation on closed XDSSafeOpen handle")
            with arena.lock:
                u8 = arena.read_range(self._fh, self._data_base + rel_start, nbytes)
                out = view_u8_as_tensor(u8, shape, dtype).clone()
                sync_device(self._torch, self._device)
                return out

    def get_tensor(self, name: str):
        _n, s, e, shape, _ds, dtype = self._by_name[name]
        return self._read_range(s, e - s, shape, dtype)

    def get_tensors(self) -> dict:
        return load_safetensors_device(self._client, self._jfs_path, device=self._device, slab_size=self._arena_size, _torch=self._torch)

    def get_slice(self, name: str) -> XDSSafeSlice:
        _n, s, e, shape, ds, dtype = self._by_name[name]
        return XDSSafeSlice(self, s, e, shape, ds, dtype)


_HOOK_LOCK = threading.Lock()
_HOOK = {"enabled": False, "orig_open": None, "orig_torch_open": None, "orig_load": None, "refs": [], "cfg": None}


def _route_hook(filename, framework, device, cfg):
    if framework != "pt":
        return None
    torch = import_torch(cfg["_torch"])
    if is_accelerator_device(torch, device):
        eff_dev = resolve_torch_device(torch, device)
    elif cfg["target_device"] is not None:
        eff_dev = resolve_torch_device(torch, cfg["target_device"])
    else:
        return None
    resolved = resolve_client_and_path(filename, strict=False, **cfg["resolve_kw"])
    return (resolved[0], resolved[1], eff_dev) if resolved is not None else None


def enable_safetensors_xds(
    client=None, *, target_device=None, arena_size=None,
    _safetensors=None, _safetensors_torch=None, _torch=None, **resolve_kw,
) -> None:
    """Opt-in JuiceFS xDS P2P DMA hook for ``safetensors.safe_open`` and ``load_file``.

    GPU device calls route through xDS automatically; CPU calls stay on CPU unless
    *target_device* (e.g. ``"cuda:0"``) is explicitly provided. Non-JuiceFS files pass through.
    """
    if _safetensors is None:
        import safetensors as _safetensors
    if _safetensors_torch is None:
        import safetensors.torch as _safetensors_torch
    resolve_kw["client"] = client
    cfg = {
        "target_device": target_device,
        "arena_size": int(arena_size) if arena_size is not None else DEFAULT_SHARED_ARENA_BYTES,
        "resolve_kw": resolve_kw,
        "_st": _safetensors, "_st_torch": _safetensors_torch, "_torch": _torch,
    }

    with _HOOK_LOCK:
        if _HOOK["enabled"]:
            _HOOK["cfg"] = cfg
            return
        orig_open = _safetensors.safe_open
        orig_torch_open = getattr(_safetensors_torch, "safe_open", orig_open)
        orig_load = _safetensors_torch.load_file

        def _xds_open(filename, framework="pt", device="cpu", *args, **kwargs):
            active = _HOOK["cfg"]
            routed = _route_hook(filename, framework, device, active) if active else None
            if routed is not None:
                return XDSSafeOpen(routed[0], routed[1], routed[2], arena_size=active["arena_size"], _torch=active["_torch"])
            return orig_open(filename, framework=framework, device=device, *args, **kwargs)

        def _xds_load(filename, device="cpu", *args, **kwargs):
            active = _HOOK["cfg"]
            routed = _route_hook(filename, "pt", device, active) if active else None
            if routed is not None:
                return load_safetensors_device(routed[0], routed[1], device=routed[2], slab_size=active["arena_size"], _torch=active["_torch"])
            return orig_load(filename, device=device, *args, **kwargs)

        _safetensors.safe_open = _xds_open
        if hasattr(_safetensors_torch, "safe_open"):
            _safetensors_torch.safe_open = _xds_open
        _safetensors_torch.load_file = _xds_load

        refs = []
        for name, mod in list(sys.modules.items()):
            if mod is None or mod in (_safetensors, _safetensors_torch) or name == "juicefs" or name.startswith("juicefs."):
                continue
            for attr, orig_fn, new_fn in (("safe_open", orig_open, _xds_open), ("load_file", orig_load, _xds_load)):
                try:
                    if getattr(mod, attr, None) is orig_fn:
                        setattr(mod, attr, new_fn)
                        refs.append((mod, attr, orig_fn))
                except Exception:
                    pass

        _HOOK.update({"enabled": True, "orig_open": orig_open, "orig_torch_open": orig_torch_open, "orig_load": orig_load, "refs": refs, "cfg": cfg})


def disable_safetensors_xds() -> None:
    """Restore original ``safetensors.safe_open`` and ``safetensors.torch.load_file``."""
    with _HOOK_LOCK:
        if not _HOOK["enabled"]:
            return
        cfg = _HOOK["cfg"]
        cfg["_st"].safe_open = _HOOK["orig_open"]
        if hasattr(cfg["_st_torch"], "safe_open"):
            cfg["_st_torch"].safe_open = _HOOK["orig_torch_open"]
        cfg["_st_torch"].load_file = _HOOK["orig_load"]
        for mod, attr, orig_fn in _HOOK["refs"]:
            try:
                setattr(mod, attr, orig_fn)
            except Exception:
                pass
        _HOOK.update({"enabled": False, "orig_open": None, "orig_torch_open": None, "orig_load": None, "refs": [], "cfg": None})


@contextlib.contextmanager
def use_safetensors_xds(*args, **kwargs):
    prev_enabled, prev_cfg = _HOOK["enabled"], _HOOK["cfg"]
    enable_safetensors_xds(*args, **kwargs)
    try:
        yield
    finally:
        if prev_enabled and prev_cfg is not None:
            with _HOOK_LOCK:
                _HOOK["cfg"] = prev_cfg
        else:
            disable_safetensors_xds()
