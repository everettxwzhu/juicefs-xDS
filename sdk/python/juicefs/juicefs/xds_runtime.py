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

"""Shared xDS runtime: FUSE path resolution, client/arena pooling, and batch DMA packing."""

import atexit
import json
import os
import posixpath
import threading
import weakref

_DEFAULT_ALIGN = 4096
DEFAULT_BULK_ARENA_BYTES = 1536 << 20
DEFAULT_SHARED_ARENA_BYTES = 256 << 20


def import_torch(_torch=None):
    if _torch is not None:
        return _torch
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required for JuiceFS xDS device loading.") from exc
    return torch


def _detect_accelerator_backend(torch_mod) -> tuple:
    """Detect the active PyTorch accelerator ``(dev_type, current_idx)`` without vendor hardcoding."""
    acc = getattr(torch_mod, "accelerator", None)
    if acc is not None and getattr(acc, "is_available", lambda: False)():
        cur = acc.current_accelerator()
        dev_type = getattr(cur, "type", str(cur))
        idx_fn = getattr(acc, "current_device_index", None)
        return dev_type, (int(idx_fn()) if callable(idx_fn) else 0)

    # Fallback for older PyTorch releases or lightweight mocks without torch.accelerator.
    for attr in dir(torch_mod):
        if attr.startswith("_") or attr in ("cpu", "meta", "backends", "distributed", "accelerator"):
            continue
        mod = getattr(torch_mod, attr, None)
        is_avail = getattr(mod, "is_available", None)
        cur_dev = getattr(mod, "current_device", None)
        if callable(is_avail) and callable(cur_dev):
            try:
                if is_avail():
                    return attr, int(cur_dev())
            except Exception:
                continue
    raise RuntimeError("No available PyTorch accelerator detected; pass an explicit device specifier.")


def resolve_torch_device(torch_mod, device=None):
    """Normalize a device specifier; defaults to the active accelerator (respecting local_rank)."""
    if device is None:
        dev_type, cur_idx = _detect_accelerator_backend(torch_mod)
        return torch_mod.device(dev_type, cur_idx)
    if isinstance(device, int):
        dev_type, _ = _detect_accelerator_backend(torch_mod)
        return torch_mod.device(dev_type, device)
    dev = torch_mod.device(device)
    if is_accelerator_device(torch_mod, dev) and getattr(dev, "index", None) is None:
        mod = getattr(torch_mod, dev.type, None)
        if mod is not None and getattr(mod, "is_available", lambda: False)() and hasattr(mod, "current_device"):
            return torch_mod.device(dev.type, int(mod.current_device()))
        acc = getattr(torch_mod, "accelerator", None)
        if acc is not None and getattr(acc, "is_available", lambda: False)():
            cur = acc.current_accelerator()
            if getattr(cur, "type", str(cur)) == dev.type and hasattr(acc, "current_device_index"):
                return torch_mod.device(dev.type, int(acc.current_device_index()))
        return torch_mod.device(dev.type, 0)
    return dev


def is_accelerator_device(torch_mod, device) -> bool:
    if device is None:
        return False
    if isinstance(device, int):
        return True
    dev_type = device.strip().lower().split(":", 1)[0] if isinstance(device, str) else str(getattr(device, "type", device)).lower()
    return bool(dev_type) and dev_type not in ("cpu", "meta")


def sync_device(torch_mod, dev) -> None:
    """Synchronize accelerator work on *dev* before DMA overwrites or unregisters memory."""
    acc = getattr(torch_mod, "accelerator", None)
    if acc is not None and hasattr(acc, "synchronize"):
        try:
            acc.synchronize(dev)
            return
        except Exception:
            pass
    dev_type = getattr(dev, "type", str(dev).split(":", 1)[0])
    mod = getattr(torch_mod, dev_type, None)
    if mod is not None and hasattr(mod, "synchronize"):
        try:
            mod.synchronize(dev)
        except TypeError:
            mod.synchronize()


def align_up(n: int, unit: int) -> int:
    return ((n + unit - 1) // unit) * unit if n > 0 else 0


def client_io_unit(client) -> int:
    try:
        u = int(client.device_io_unit()) if hasattr(client, "device_io_unit") else 0
    except Exception:
        u = 0
    return u if u > 0 else _DEFAULT_ALIGN


def env_arena_bytes(default_bytes: int = DEFAULT_BULK_ARENA_BYTES) -> int:
    raw = os.environ.get("JUICEFS_XDS_ARENA_MB") or os.environ.get("JUICEFS_XDS_SLAB_MB")
    return (int(raw) << 20) if (raw and int(raw) > 0) else default_bytes


def view_u8_as_tensor(u8_slice, shape, dtype, strides=None):
    """View a 1D uint8 device slice as ``(shape, dtype)``, cloning on-device if unaligned."""
    itemsize = int(dtype.itemsize)
    if itemsize > 1 and (int(u8_slice.data_ptr()) % itemsize) != 0:
        u8_slice = u8_slice.clone()
    flat = u8_slice.view(dtype)
    if strides is None:
        return flat.view(shape)
    base_off = flat.storage_offset() if hasattr(flat, "storage_offset") else 0
    return flat.as_strided(shape, strides, base_off)


def _read_mount_dot_config(mount_point: str) -> tuple:
    for fname in (".jfs.config", ".config"):
        try:
            with open(os.path.join(mount_point, fname), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return (
                str((data.get("Format") or {}).get("Name") or ""),
                str(data.get("Subdir") or ""),
                str((data.get("Chunk") or {}).get("XDSService") or ""),
            )
        except (OSError, ValueError):
            continue
    return "", "", ""


def _match_mount_prefix(path_str: str, mount_point: str):
    norm_mp = os.path.normpath(mount_point)
    prefix = norm_mp if norm_mp == "/" else norm_mp + os.sep
    for cand in (os.path.abspath(path_str), os.path.realpath(path_str)):
        norm_p = os.path.normpath(cand)
        if norm_p == norm_mp:
            return ""
        if norm_p.startswith(prefix):
            return norm_p[len(prefix):]
    return None


def resolve_jfs_path(path, *, mount_point=None, volume=None, subdir=None, proc_mounts_path="/proc/mounts"):
    """Map a JuiceFS FUSE path or ``jfs://`` URI to ``(jfs_path, volume, xds_service)`` or None."""
    path_str = os.fspath(path)
    if path_str.startswith("jfs://"):
        rest = path_str[len("jfs://"):]
        if rest.startswith("/"):
            return posixpath.normpath(rest), (volume or os.environ.get("JUICEFS_XDS_VOLUME", "")), ""
        uri_vol, _, rel = rest.partition("/")
        return posixpath.normpath("/" + rel), (volume or uri_vol), ""

    candidates = []
    explicit_mp = mount_point or os.environ.get("JUICEFS_XDS_MOUNT")
    if explicit_mp:
        cfg_vol, cfg_sub, cfg_xds = _read_mount_dot_config(explicit_mp)
        candidates.append((explicit_mp, cfg_vol, cfg_sub, cfg_xds))
    else:
        try:
            with open(proc_mounts_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) < 3 or parts[2] != "fuse.juicefs":
                        continue
                    mp = os.path.normpath(parts[1].replace("\\040", " ").replace("\\011", "\t").replace("\\134", "\\"))
                    vol = parts[0].split(":", 1)[1] if parts[0].startswith("JuiceFS:") else ""
                    cfg_vol, cfg_sub, cfg_xds = _read_mount_dot_config(mp)
                    candidates.append((mp, cfg_vol or vol, cfg_sub, cfg_xds))
        except OSError:
            pass
        candidates.sort(key=lambda c: len(c[0]), reverse=True)

    for mp, mp_vol, mp_sub, mp_xds in candidates:
        rel = _match_mount_prefix(path_str, mp)
        if rel is not None:
            use_sub = (subdir if subdir is not None else (os.environ.get("JUICEFS_XDS_SUBDIR") or mp_sub)).strip("/")
            rel_posix = rel.replace(os.sep, "/").lstrip("/")
            jpath = posixpath.normpath("/" + "/".join(p for p in (use_sub, rel_posix) if p))
            return jpath, (volume or os.environ.get("JUICEFS_XDS_VOLUME") or mp_vol), mp_xds
    return None


def plan_aligned_fills(file_spans: list, io_unit: int, arena_bytes: int, *, max_gap_units: int = 2) -> list:
    """Coalesce per-file byte spans into ``io_unit``-aligned windows packed across files.

    *file_spans* is ``[(file_idx, [(abs_off, nbytes, payload), ...]), ...]``.
    Returns fills, each a list of ``(file_idx, aligned_off, buf_off, win_len, items)``
    where each item is ``(rel_off_in_win, nbytes, payload)``.
    """
    fills, cur_wins, cur_buf_off = [], [], 0
    max_gap = max_gap_units * io_unit

    for file_idx, spans in file_spans:
        ordered = sorted(spans, key=lambda s: s[0])
        i, n = 0, len(ordered)
        while i < n:
            s0, len0, pay0 = ordered[i]
            e0 = s0 + len0
            a_off = s0 & ~(io_unit - 1)
            a_end = align_up(e0, io_unit)
            if a_end - a_off > arena_bytes:
                raise ValueError(f"aligned DMA window ({a_end - a_off} B) exceeds arena ({arena_bytes} B)")
            if cur_buf_off + (a_end - a_off) > arena_bytes:
                fills.append(cur_wins)
                cur_wins, cur_buf_off = [], 0

            avail = arena_bytes - cur_buf_off
            items = [(s0 - a_off, len0, pay0)]
            win_raw_end, win_a_end = e0, a_end
            j = i + 1
            while j < n:
                s2, len2, pay2 = ordered[j]
                e2 = s2 + len2
                if s2 - win_raw_end > max_gap:
                    break
                cand_end = max(win_a_end, align_up(e2, io_unit))
                if cand_end - a_off > avail:
                    break
                items.append((s2 - a_off, len2, pay2))
                win_raw_end = max(win_raw_end, e2)
                win_a_end = cand_end
                j += 1

            win_len = win_a_end - a_off
            cur_wins.append((file_idx, a_off, cur_buf_off, win_len, items))
            cur_buf_off += win_len
            i = j

    if cur_wins:
        fills.append(cur_wins)
    return fills


def exec_fill_batch(client, open_files: dict, opener, dev_buf, windows: list) -> int:
    """Execute one cross-file arena fill via ``client.pread_device_batch``."""
    reqs = []
    for file_idx, a_off, buf_off, win_len, _items in windows:
        fh = open_files.get(file_idx)
        if fh is None:
            fh = opener(file_idx)
            open_files[file_idx] = fh
        reqs.append((fh, a_off, dev_buf, buf_off, win_len))

    if hasattr(client, "pread_device_batch"):
        lens = client.pread_device_batch(reqs)
    else:
        lens = [fh.pread_device(db, length=wl, file_offset=ao, buf_offset=bo) for (fh, ao, db, bo, wl) in reqs]

    total = 0
    for got, (file_idx, a_off, _bo, _wl, items) in zip(lens, windows):
        need = max(rel + nbytes for rel, nbytes, _pay in items)
        if got < need:
            raise EOFError(f"short xDS read on file#{file_idx} at {a_off}: got {got}, need {need}")
        total += int(got)
    return total


class DeviceArena:
    """Thread-safe, pre-registered, ``io_unit``-aligned VRAM staging buffer."""

    def __init__(self, client, device, size_bytes: int, *, _torch=None):
        self._torch = import_torch(_torch)
        self.client = client
        self.device = resolve_torch_device(self._torch, device)
        self.io_unit = client_io_unit(client)
        self.lock = threading.RLock()
        self._pid = os.getpid()
        self._raw = self.slab = self.dev_buf = None
        self.size = 0
        self.closed = False
        self._allocate(size_bytes)

    def _allocate(self, min_bytes: int) -> None:
        target = align_up(max(int(min_bytes), self.io_unit), self.io_unit)
        raw = self._torch.empty(target + self.io_unit, dtype=self._torch.uint8, device=self.device)
        pad = (self.io_unit - (int(raw.data_ptr()) % self.io_unit)) % self.io_unit
        slab = raw.narrow(0, pad, target)
        self.dev_buf = self.client.register_device_buffer(slab)
        self._raw, self.slab, self.size = raw, slab, target

    def ensure_capacity(self, min_bytes: int) -> None:
        with self.lock:
            if self.closed:
                raise RuntimeError("DeviceArena is closed")
            need = align_up(int(min_bytes), self.io_unit)
            if need <= self.size:
                return
            sync_device(self._torch, self.device)
            old_buf = self.dev_buf
            self._raw = self.slab = self.dev_buf = None
            self.size = 0
            if old_buf is not None:
                old_buf.close()
            self._allocate(need)

    def read_range(self, fobj, file_offset: int, nbytes: int):
        """Read ``[file_offset, file_offset + nbytes)`` into the arena while holding ``self.lock``."""
        if nbytes == 0:
            return self.slab.narrow(0, 0, 0)
        a_off = file_offset & ~(self.io_unit - 1)
        win_len = align_up(file_offset + nbytes, self.io_unit) - a_off
        if win_len > self.size:
            self.ensure_capacity(win_len)
        valid, pad, _ = fobj.pread_device_aligned_window(
            self.dev_buf, length=nbytes, file_offset=file_offset, buf_offset=0, alignment=self.io_unit
        )
        if valid < nbytes:
            raise EOFError(f"short xDS read at {file_offset}: got {valid}, expected {nbytes}")
        return self.slab.narrow(0, pad, nbytes)

    def close(self) -> None:
        if getattr(self, "_pid", None) not in (None, os.getpid()):
            # Never synchronize parent accelerator context or unregister parent buffer after fork.
            self.closed = True
            self._raw = self.slab = self.dev_buf = None
            self.size = 0
            return
        with self.lock:
            if self.closed:
                return
            self.closed = True
            if self.dev_buf is not None:
                try:
                    sync_device(self._torch, self.device)
                finally:
                    try:
                        self.dev_buf.close()
                    finally:
                        self._raw = self.slab = self.dev_buf = None
                        self.size = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


_POOL_LOCK = threading.Lock()
_CLIENT_CACHE: dict = {}
_SHARED_ARENAS: dict = {}


def resolve_xds_rank_world(xds_rank=None, xds_world_size=None) -> tuple:
    """Resolve node-local ``(rank, world_size)`` for ``xds_service`` queue ownership."""
    rank_raw = xds_rank if xds_rank is not None else (
        os.environ.get("JUICEFS_XDS_RANK") or os.environ.get("LOCAL_RANK")
    )
    world_raw = xds_world_size if xds_world_size is not None else (
        os.environ.get("JUICEFS_XDS_WORLD_SIZE") or os.environ.get("LOCAL_WORLD_SIZE")
    )
    rank = int(rank_raw) if rank_raw is not None and str(rank_raw) != "" else 0
    world = int(world_raw) if world_raw is not None and str(world_raw) != "" else 1
    if rank < 0 or world < 1 or rank >= world:
        raise ValueError(
            f"invalid xDS rank/world_size ({rank}/{world}); "
            "require 0 <= rank < world_size (set JUICEFS_XDS_RANK/JUICEFS_XDS_WORLD_SIZE or LOCAL_RANK/LOCAL_WORLD_SIZE)"
        )
    return rank, world


def _client_is_healthy(cli) -> bool:
    if cli is None or not getattr(cli, "h", 1):
        return False
    check = getattr(cli, "device_healthy", None)
    return True if check is None else bool(check())


def get_or_create_client(
    *, name: str, meta: str, xds_service: str, xds_cache_size=None, xds_queue_depth=None,
    xds_rank=None, xds_world_size=None, open_cache=None, cache_dir=None, cache_size=None,
    client_factory=None,
):
    cache_sz = str(xds_cache_size if xds_cache_size is not None else os.environ.get("JUICEFS_XDS_CACHE_SIZE", "0"))
    q_depth = int(xds_queue_depth if xds_queue_depth is not None else os.environ.get("JUICEFS_XDS_QUEUE_DEPTH", "64"))
    rank, world_size = resolve_xds_rank_world(xds_rank, xds_world_size)
    # Default open_cache="0" preserves close-to-open consistency when checkpoints or files
    # are overwritten via FUSE; immutable read-only workloads may opt in via JUICEFS_XDS_OPEN_CACHE.
    eff_open_cache = str(open_cache if open_cache is not None else os.environ.get("JUICEFS_XDS_OPEN_CACHE", "0"))
    eff_bcache_dir = str(cache_dir if cache_dir is not None else os.environ.get("JUICEFS_XDS_BCACHE_DIR", "memory"))
    eff_bcache_sz = str(cache_size if cache_size is not None else os.environ.get("JUICEFS_XDS_BCACHE_SIZE", "0"))
    key = (
        str(name), str(meta), str(xds_service), cache_sz, q_depth, rank, world_size,
        eff_open_cache, eff_bcache_dir, eff_bcache_sz,
    )
    stale_cli = None
    with _POOL_LOCK:
        existing = _CLIENT_CACHE.get(key)
        if _client_is_healthy(existing):
            return existing
        if existing is not None:
            _CLIENT_CACHE.pop(key, None)
            stale_cli = existing
    # Release arenas and terminate a faulted client outside _POOL_LOCK before reconnecting
    # so the old session vacates its xds_service rank slot.
    if stale_cli is not None:
        release_shared_arenas(stale_cli)
        try:
            stale_cli.close(terminate=True)
        except Exception:
            pass
    with _POOL_LOCK:
        existing = _CLIENT_CACHE.get(key)
        if _client_is_healthy(existing):
            return existing
        if client_factory is None:
            from .juicefs import Client
            client_factory = Client
        cli = client_factory(
            name=name, meta=meta, xds_service=xds_service,
            xds_cache_size=cache_sz, xds_rank=rank, xds_world_size=world_size,
            xds_queue_depth=q_depth, cache_dir=eff_bcache_dir, cache_size=eff_bcache_sz,
            open_cache=eff_open_cache, no_usage_report=True,
        )
        _CLIENT_CACHE[key] = cli
        return cli


def resolve_client_and_path(
    path, *, client=None, mount_point=None, meta=None, volume=None, subdir=None,
    xds_service=None, xds_cache_size=None, xds_queue_depth=None, xds_rank=None, xds_world_size=None,
    open_cache=None, cache_dir=None, cache_size=None,
    strict: bool = False, proc_mounts_path: str = "/proc/mounts", client_factory=None,
):
    resolved = resolve_jfs_path(path, mount_point=mount_point, volume=volume, subdir=subdir, proc_mounts_path=proc_mounts_path)
    if resolved is None:
        if strict:
            raise ValueError(f"Path {os.fspath(path)!r} is not on a JuiceFS mount or jfs:// URI.")
        return None

    jfs_path, res_vol, res_xds = resolved
    if client is not None:
        return client, jfs_path

    use_meta = meta or os.environ.get("JUICEFS_XDS_META", "")
    use_svc = xds_service or res_xds or os.environ.get("JUICEFS_XDS_SERVICE", "")
    use_vol = volume or os.environ.get("JUICEFS_XDS_VOLUME", "") or res_vol
    if not (use_meta and use_svc and use_vol):
        if strict:
            raise ValueError("Missing JuiceFS xDS config: set JUICEFS_XDS_META and JUICEFS_XDS_SERVICE.")
        return None

    cli = get_or_create_client(
        name=use_vol, meta=use_meta, xds_service=use_svc,
        xds_cache_size=xds_cache_size, xds_queue_depth=xds_queue_depth,
        xds_rank=xds_rank, xds_world_size=xds_world_size,
        open_cache=open_cache, cache_dir=cache_dir, cache_size=cache_size,
        client_factory=client_factory,
    )
    return cli, jfs_path


def get_shared_arena(client, device, min_bytes: int = DEFAULT_SHARED_ARENA_BYTES, *, _torch=None) -> DeviceArena:
    torch_mod = import_torch(_torch)
    dev = resolve_torch_device(torch_mod, device)
    key = (id(client), str(dev))
    with _POOL_LOCK:
        entry = _SHARED_ARENAS.get(key)
        if entry is not None:
            cli_ref, arena = entry
            if cli_ref() is client and not arena.closed and arena.dev_buf and not getattr(arena.dev_buf, "closed", False):
                arena.ensure_capacity(min_bytes)
                return arena
            try:
                arena.close()
            except Exception:
                pass
            _SHARED_ARENAS.pop(key, None)

        arena = DeviceArena(client, dev, min_bytes, _torch=torch_mod)
        try:
            cli_ref = weakref.ref(client)
        except TypeError:
            cli_ref = lambda c=client: c
        _SHARED_ARENAS[key] = (cli_ref, arena)
        return arena


def release_shared_arenas(client=None) -> None:
    with _POOL_LOCK:
        for key in list(_SHARED_ARENAS):
            cli_ref, arena = _SHARED_ARENAS[key]
            if client is None or cli_ref() is client:
                _SHARED_ARENAS.pop(key, None)
                try:
                    arena.close()
                except Exception:
                    pass


def shutdown_xds_runtime() -> None:
    release_shared_arenas(None)
    with _POOL_LOCK:
        clients = list(_CLIENT_CACHE.values())
        _CLIENT_CACHE.clear()
    for cli in clients:
        try:
            cli.close(terminate=True)
        except Exception:
            pass


def _reset_runtime_after_fork() -> None:
    """Drop inherited parent clients/arenas in forked children without touching parent handles."""
    global _POOL_LOCK
    _POOL_LOCK = threading.Lock()
    for _cli_ref, arena in list(_SHARED_ARENAS.values()):
        arena.closed = True
        arena._raw = arena.slab = arena.dev_buf = None
        arena.size = 0
    _SHARED_ARENAS.clear()
    _CLIENT_CACHE.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_runtime_after_fork)

atexit.register(shutdown_xds_runtime)
