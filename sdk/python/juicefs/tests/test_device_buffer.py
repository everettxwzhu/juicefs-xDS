import gc
import io
import os
import sys
import unittest
import weakref
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from juicefs import juicefs as jfs  # noqa: E402


class FakeLib:
    """In-memory mock of libjfs device exports following global unique handle semantics."""
    def __init__(self):
        self.next_id = 0
        self.handles = {}  # client_h -> {handle: (ptr, size)}
        self.fail_next_unregister = False
        self.unregister_calls = 0

    def jfs_register_device_buffer(self, tid, h, ptr, size):
        self.next_id += 1
        hid = self.next_id
        self.handles.setdefault(h.value, {})[hid] = (ptr.value, size.value)
        return hid

    def jfs_unregister_device_buffer(self, tid, h, handle):
        self.unregister_calls += 1
        if self.fail_next_unregister:
            self.fail_next_unregister = False
            raise OSError(16, "Device or resource busy")
        tbl = self.handles.get(h.value, {})
        if handle.value not in tbl:
            raise OSError(2, "No such file or directory")
        del tbl[handle.value]
        return 0

    def jfs_pread_device(self, tid, fd, handle, buf_off, length, file_off):
        return length.value

    def jfs_pread_device_batch(self, tid, h, arr, count):
        for i in range(count.value):
            arr[i].bytes_read = arr[i].length
        return 0

    def jfs_close(self, tid, fd):
        return 0

    def jfs_term(self, tid, h, terminate):
        return 0


class FakeClient(jfs.Client):
    def __init__(self, lib, h):
        self.lib = lib
        self.h = h


class DummyTensor:
    def __init__(self, ptr, nbytes, device="accel:0", contiguous=True):
        self._ptr = ptr
        self._nbytes = nbytes
        self.device = device
        self._contig = contiguous

    def data_ptr(self):
        return self._ptr

    def numel(self):
        return self._nbytes // 4

    def element_size(self):
        return 4

    def is_contiguous(self):
        return self._contig


class DummyArray:
    def __init__(self, ptr, count, readonly=False):
        self.__cuda_array_interface__ = {
            "data": (ptr, readonly),
            "shape": (count,),
            "typestr": "<u4",
            "strides": None,
        }


def _build_safetensors(tensors_dict, pad_spaces=0, metadata=None):
    import json
    import struct
    body, header = bytearray(), ({} if metadata is None else {"__metadata__": metadata})
    for name, (dtype_str, shape, raw_bytes) in tensors_dict.items():
        s = len(body)
        body.extend(raw_bytes)
        header[name] = {"dtype": dtype_str, "shape": list(shape), "data_offsets": [s, len(body)]}
    hb = json.dumps(header).encode("utf-8") + (b" " * pad_spaces)
    return struct.pack("<Q", len(hb)) + hb + bytes(body)


def _make_xds_mock_env(vfs_map, *, current_dev=0, events=None):
    """Shared lightweight mock torch + in-memory JuiceFS client for xDS SDK unit tests."""
    import stat as _stat
    events = events if events is not None else []
    reg_slabs = {}

    def _prod(shp):
        p = 1
        for d in shp:
            p *= d
        return p

    def _cstrides(shp):
        st = [1] * len(shp)
        for k in range(len(shp) - 2, -1, -1):
            st[k] = st[k + 1] * shp[k + 1]
        return tuple(st)

    class _DT:
        def __init__(self, name, itemsize):
            self.name, self.itemsize = name, itemsize

    class _Dev:
        def __init__(self, spec, idx=None):
            if isinstance(spec, _Dev):
                self.type, self.index = spec.type, spec.index if idx is None else idx
            else:
                p = str(spec).split(":")
                self.type, self.index = p[0], int(p[1]) if len(p) > 1 else idx

        def __str__(self):
            return f"{self.type}:{self.index}" if self.index is not None else self.type

    class _Ten:
        def __init__(self, buf, off, ln, dt, shp, dev=None, strides=None, base=0x80000000):
            self._buf, self._off, self._len = buf, off, ln
            self.dtype, self.shape = dt, tuple(shp)
            self._st = _cstrides(self.shape) if strides is None else tuple(strides)
            self.device, self._base = dev or _Dev("cuda", current_dev), base

        def data_ptr(self): return self._base + self._off
        def storage_offset(self): return self._off // self.dtype.itemsize
        def size(self): return self.shape
        def detach(self): return self

        def narrow(self, dim, start, length):
            assert dim == 0
            step = (self._st[0] if self._st else 1) * self.dtype.itemsize
            return _Ten(self._buf, self._off + start * step, length * step, self.dtype, (length,) + self.shape[1:], self.device, self._st, self._base)

        def view(self, arg):
            if isinstance(arg, _DT):
                if self.data_ptr() % arg.itemsize != 0:
                    raise RuntimeError("unaligned view")
                return _Ten(self._buf, self._off, self._len, arg, (self._len // arg.itemsize,), self.device, None, self._base)
            return _Ten(self._buf, self._off, self._len, self.dtype, tuple(arg), self.device, None, self._base)

        def as_strided(self, size, stride, storage_offset=0):
            # Mirror PyTorch semantics: storage_offset is relative to underlying storage byte 0.
            return _Ten(self._buf, storage_offset * self.dtype.itemsize, self._len, self.dtype, size, self.device, stride, self._base)

        def tobytes(self):
            isz = self.dtype.itemsize
            if self._st == _cstrides(self.shape):
                return bytes(self._buf[self._off : self._off + _prod(self.shape) * isz])
            out = bytearray()

            def _walk(dim, elem_base):
                if dim == len(self.shape):
                    pos = self._off + elem_base * isz
                    out.extend(self._buf[pos : pos + isz])
                    return
                for idx in range(self.shape[dim]):
                    _walk(dim + 1, elem_base + idx * self._st[dim])

            _walk(0, 0)
            return bytes(out)

        def clone(self):
            raw = bytearray(self.tobytes())
            return _Ten(raw, 0, len(raw), self.dtype, self.shape, self.device, None, 0x90000000)

        def copy_(self, src):
            raw = src.tobytes()
            self._buf[self._off : self._off + len(raw)] = raw
            return self

        def __getitem__(self, key):
            tup = key if isinstance(key, tuple) else (key,)
            axes = list(tup) + [slice(None)] * (len(self.shape) - len(tup))
            isz = self.dtype.itemsize
            axis_ids, out_shape = [], []
            for dim_sz, ax in zip(self.shape, axes):
                if isinstance(ax, int):
                    axis_ids.append([ax + dim_sz if ax < 0 else ax])
                else:
                    idxs = list(range(*ax.indices(dim_sz)))
                    axis_ids.append(idxs)
                    out_shape.append(len(idxs))
            out = bytearray()

            def _walk(dim, elem_base):
                if dim == len(axis_ids):
                    pos = self._off + elem_base * isz
                    out.extend(self._buf[pos : pos + isz])
                    return
                for idx in axis_ids[dim]:
                    _walk(dim + 1, elem_base + idx * self._st[dim])

            _walk(0, 0)
            return _Ten(out, 0, len(out), self.dtype, tuple(out_shape), self.device, None, 0x91000000)

    class _Cuda:
        @staticmethod
        def is_available(): return True
        @staticmethod
        def current_device(): return current_dev
        @staticmethod
        def synchronize(dev=None): events.append("sync")

    class _Torch:
        bool, uint8, int8 = _DT("BOOL", 1), _DT("U8", 1), _DT("I8", 1)
        int16, uint16, float16, bfloat16 = _DT("I16", 2), _DT("U16", 2), _DT("F16", 2), _DT("BF16", 2)
        int32, uint32, float32 = _DT("I32", 4), _DT("U32", 4), _DT("F32", 4)
        float64, int64, uint64 = _DT("F64", 8), _DT("I64", 8), _DT("U64", 8)
        cuda = _Cuda

        @staticmethod
        def device(spec, idx=None): return _Dev(spec, idx)

        @staticmethod
        def empty(shape, dtype=None, device=None):
            shp = (shape,) if isinstance(shape, int) else tuple(shape)
            buf = bytearray(_prod(shp) * dtype.itemsize)
            return _Ten(buf, 0, len(buf), dtype, shp, _Dev(device) if device is not None else _Dev("cuda", current_dev))

    class _MemFile:
        def __init__(self, path, data, dma_calls):
            self.path, self._data, self._pos, self._dma_calls = path, data, 0, dma_calls

        def __enter__(self): return self
        def __exit__(self, *a): pass
        def close(self): pass

        def seek(self, off, whence=0):
            self._pos = off if whence == 0 else (self._pos + off if whence == 1 else len(self._data) + off)
            return self._pos

        def read(self, n=-1):
            out = self._data[self._pos :] if (n is None or n < 0) else self._data[self._pos : self._pos + n]
            self._pos += len(out)
            return out

        def pread_device(self, dev_buf, length, file_offset=0, buf_offset=0):
            chunk = self._data[file_offset : file_offset + length]
            slab = reg_slabs[dev_buf.handle]
            dst = slab._off + buf_offset
            slab._buf[dst : dst + len(chunk)] = chunk
            self._dma_calls.append((self.path, file_offset, length))
            events.append(("dma", self.path, file_offset, length))
            return len(chunk)

        def pread_device_aligned_window(self, dev_buf, length, file_offset=0, buf_offset=0, alignment=4096):
            a_off = file_offset & ~(alignment - 1)
            lead = file_offset - a_off
            win_len = ((file_offset + length + alignment - 1) & ~(alignment - 1)) - a_off
            n = self.pread_device(dev_buf, win_len, file_offset=a_off, buf_offset=buf_offset)
            return min(length, max(0, n - lead)), lead, n

    class _MemClient:
        def __init__(self):
            self.h, self.dma_calls, self.batch_calls = 1, [], []
            self.reg_count = self.unreg_count = 0

        def device_io_unit(self): return 4096

        def stat(self, p):
            pn = p.rstrip("/") or "/"
            if pn in vfs_map:
                return os.stat_result((_stat.S_IFREG | 0o644, 0, 0, 1, 0, 0, len(vfs_map[pn]), 0, 0, 0))
            pref = "/" if pn == "/" else pn + "/"
            if any(k.startswith(pref) for k in vfs_map):
                return os.stat_result((_stat.S_IFDIR | 0o755, 0, 0, 1, 0, 0, 0, 0, 0, 0))
            raise FileNotFoundError(p)

        def listdir(self, p):
            pref = (p.rstrip("/") or "") + "/"
            return sorted({k[len(pref):].split("/", 1)[0] for k in vfs_map if k.startswith(pref)})

        def open(self, p, mode="rb", buffering=-1):
            return _MemFile(p, vfs_map[p], self.dma_calls)

        def pread_device_batch(self, reqs):
            self.batch_calls.append([(f.path, off, boff, ln) for (f, off, _db, boff, ln) in reqs])
            return [f.pread_device(db, ln, file_offset=off, buf_offset=boff) for (f, off, db, boff, ln) in reqs]

        def register_device_buffer(self, tensor):
            self.reg_count += 1
            hid = self.reg_count
            reg_slabs[hid] = tensor
            events.append("register")

            class _H:
                handle, closed = hid, False

                def close(_s):
                    if not _s.closed:
                        _s.closed = True
                        self.unreg_count += 1
                        events.append("unregister")
                        reg_slabs.pop(hid, None)

                def __enter__(_s): return _s
                def __exit__(_s, *a): _s.close()

            return _H()

        def close(self, terminate=False): self.h = 0

    return _Torch, _MemClient()


class TestDeviceBufferSDK(unittest.TestCase):
    def setUp(self):
        self.lib = FakeLib()
        self.cli_a = FakeClient(self.lib, 101)
        self.cli_b = FakeClient(self.lib, 202)
        self.file_a = jfs.File(self.lib, 1, "/a.bin", "rb", jfs.MODE_READ, 4096, 0, client=self.cli_a)
        self.file_a_wo = jfs.File(self.lib, 2, "/wo.bin", "wb", jfs.MODE_WRITE, 4096, 0, client=self.cli_a)

    def test_cross_client_buffer_rejected(self):
        buf_a = self.cli_a.register_device_buffer(0x100000, 4096)
        buf_b = self.cli_b.register_device_buffer(0x200000, 4096)
        try:
            self.assertNotEqual(buf_a.handle, buf_b.handle)
            with self.assertRaises(ValueError):
                self.file_a.pread_device(buf_b, length=4096)
            with self.assertRaises(ValueError):
                self.file_a.read_device(buf_b, length=4096)
            with self.assertRaises(ValueError):
                self.cli_a.pread_device_batch([(self.file_a, 0, buf_b, 0, 4096)])
            with self.assertRaises(ValueError):
                self.cli_b.pread_device_batch([(self.file_a, 0, buf_b, 0, 4096)])
        finally:
            buf_a.close()
            buf_b.close()

    def test_tensor_owner_retained_until_unregister(self):
        t = DummyTensor(0x300000, 8192)
        ref = weakref.ref(t)
        buf = self.cli_a.register_device_buffer(t)
        del t
        gc.collect()
        self.assertIsNotNone(ref(), "tensor was garbage collected while DeviceBuffer remained registered")

        # Failed unregister must propagate OSError, keep buf open, and retain owner for retry.
        self.lib.fail_next_unregister = True
        with self.assertRaises(OSError):
            buf.close()
        self.assertFalse(buf.closed)
        gc.collect()
        self.assertIsNotNone(ref(), "tensor owner dropped even though unregister failed")

        # Retry succeeds, marks closed, and releases owner reference.
        buf.close()
        self.assertTrue(buf.closed)
        gc.collect()
        self.assertIsNone(ref(), "tensor owner was not released after successful close")

    def test_write_only_and_closed_rejected_in_single_and_batch(self):
        buf_a = self.cli_a.register_device_buffer(0x100000, 4096)
        try:
            with self.assertRaises(io.UnsupportedOperation):
                self.file_a_wo.pread_device(buf_a, length=4096)
            with self.assertRaises(io.UnsupportedOperation):
                self.cli_a.pread_device_batch([(self.file_a_wo, 0, buf_a, 0, 4096)])

            self.file_a._file.closed = True
            with self.assertRaises(ValueError):
                self.cli_a.pread_device_batch([(self.file_a, 0, buf_a, 0, 4096)])
        finally:
            buf_a.close()

    def test_readonly_array_size_bounds_and_cpu_tensor_rejected(self):
        ro_arr = DummyArray(0x400000, 1024, readonly=True)
        with self.assertRaises(ValueError):
            self.cli_a.register_device_buffer(ro_arr)

        rw_arr = DummyArray(0x400000, 1024, readonly=False)
        with self.assertRaises(ValueError):
            self.cli_a.register_device_buffer(rw_arr, size=8192)

        t = DummyTensor(0x500000, 4096)
        with self.assertRaises(ValueError):
            self.cli_a.register_device_buffer(t, size=8192)

        cpu_t = DummyTensor(0x600000, 4096, device="cpu")
        with self.assertRaises(ValueError):
            self.cli_a.register_device_buffer(cpu_t)

    def test_failed_unregister_quarantines_owner_on_del(self):
        # P1-3 path A: DeviceBuffer.__del__ after failed unregister must quarantine owner.
        t = DummyTensor(0x700000, 8192)
        ref = weakref.ref(t)
        buf = self.cli_a.register_device_buffer(t)
        hid = buf.handle
        del t
        self.lib.fail_next_unregister = True
        try:
            del buf
            gc.collect()
            self.assertIn(hid, self.lib.handles[self.cli_a.h])
            self.assertIsNotNone(ref(), "tensor owner was GC'd after __del__ failed unregister")
        finally:
            jfs._release_quarantined_owner(hid)

    def test_failed_unregister_quarantines_owner_on_client_close(self):
        # P1-3 path B: Client.close() + subsequent buf.close() after failed unregister must keep owner alive.
        t = DummyTensor(0x800000, 8192)
        ref = weakref.ref(t)
        buf = self.cli_a.register_device_buffer(t)
        hid = buf.handle
        del t
        self.lib.fail_next_unregister = True
        try:
            with self.assertRaises(OSError):
                self.cli_a.close(terminate=False)
            buf.close()
            del buf
            gc.collect()
            self.assertIn(hid, self.lib.handles[101])
            self.assertIsNotNone(ref(), "tensor owner was GC'd after Client.close() failed unregister")
        finally:
            jfs._release_quarantined_owner(hid)

    def test_client_bypass_cache_config_defaults(self):
        import json
        from unittest import mock

        captured = []

        class CaptureLib(FakeLib):
            def jfs_init(self, tid, pid, name, conf_json, user, groups, su, sg):
                captured.append(json.loads(conf_json.decode()))
                return 303

        with mock.patch.object(jfs, "JuiceFSLib", return_value=CaptureLib()):
            c1 = jfs.Client("vol", "sqlite3://test.db", xds_service="jfs_xds")
            c1.close(terminate=False)
            c2 = jfs.Client("vol", "sqlite3://test.db", xds_service="jfs_xds", cache_size="0", xds_cache_size="32M")
            c2.close(terminate=False)

        self.assertEqual(captured[0]["cacheDir"], "memory")
        self.assertEqual(captured[0]["cacheSize"], "100M")
        self.assertEqual(captured[0]["xdsService"], "jfs_xds")
        self.assertEqual(captured[0]["xdsCacheSize"], "0")
        self.assertEqual(captured[1]["cacheSize"], "0")
        self.assertEqual(captured[1]["xdsCacheSize"], "32M")

    def test_pread_device_batch_struct_packing_and_fast_cache(self):
        buf_a = self.cli_a.register_device_buffer(0x100000, 1 << 20)
        file_a2 = jfs.File(self.lib, 3, "/a2.bin", "rb", jfs.MODE_READ, 4096, 0, client=self.cli_a)
        try:
            reqs = [
                (self.file_a, 0, buf_a, 0, 4096),
                (self.file_a, 4096, buf_a, 4096, 8192),
                (file_a2, 12288, buf_a, 12288, 16384),
                (self.file_a, 16384, buf_a, 28672, 4096),
            ]
            got = self.cli_a.pread_device_batch(reqs)
            self.assertEqual(got, [4096, 8192, 16384, 4096])
            with self.assertRaises(ValueError):
                self.cli_a.pread_device_batch([(self.file_a, -1, buf_a, 0, 4096)])
        finally:
            buf_a.close()

    def test_pread_device_aligned_window(self):
        calls = []

        class RecordingLib(FakeLib):
            def __init__(self, file_size):
                super().__init__()
                self.file_size = file_size

            def jfs_pread_device(self, tid, fd, handle, buf_off, length, file_off):
                calls.append((file_off.value, buf_off.value, length.value))
                avail = max(0, self.file_size - file_off.value)
                return min(length.value, avail)

        rlib = RecordingLib(file_size=40000)
        cli = FakeClient(rlib, 404)
        f = jfs.File(rlib, 7, "/st.safetensors", "rb", jfs.MODE_READ, 40000, 0, client=cli)
        buf = cli.register_device_buffer(0x900000, 65536)
        try:
            valid, pad, win = f.pread_device_aligned_window(buf, length=12000, file_offset=14335, buf_offset=0)
            self.assertEqual((valid, pad, win), (12000, 2047, 16384))
            self.assertEqual(calls[-1], (12288, 0, 16384))

            valid, pad, win = f.pread_device_aligned_window(buf, length=10000, file_offset=35000, buf_offset=4096)
            self.assertEqual((valid, pad, win), (5000, 2232, 7232))
            self.assertEqual(calls[-1], (32768, 4096, 12288))

            with self.assertRaises(ValueError):
                f.pread_device_aligned_window(buf, length=4096, file_offset=100, buf_offset=128)
            with self.assertRaises(ValueError):
                f.pread_device_aligned_window(buf, length=4096, file_offset=100, alignment=3000)
            with self.assertRaises(ValueError):
                f.pread_device_aligned_window(buf, length=65536, file_offset=100, buf_offset=0)
        finally:
            buf.close()

    def test_read_to_tensor_reuses_open_registered_slab(self):
        reads = []

        class TrackingLib(FakeLib):
            def __init__(self):
                super().__init__()
                self.reg_calls = 0
                self.unreg_calls = 0

            def jfs_register_device_buffer(self, tid, h, ptr, size):
                self.reg_calls += 1
                return super().jfs_register_device_buffer(tid, h, ptr, size)

            def jfs_unregister_device_buffer(self, tid, h, handle):
                self.unreg_calls += 1
                return super().jfs_unregister_device_buffer(tid, h, handle)

            def jfs_pread_device(self, tid, fd, handle, buf_off, length, file_off):
                reads.append((handle.value, buf_off.value, length.value, file_off.value))
                return length.value

        tlib = TrackingLib()
        cli = FakeClient(tlib, 505)
        f = jfs.File(tlib, 8, "/weights.bin", "rb", jfs.MODE_READ, 65536, 0, client=cli)

        with cli.register_device_buffer(0x2000000, 65536) as slab:
            self.assertEqual((tlib.reg_calls, tlib.unreg_calls), (1, 0))
            sub_tensor = DummyTensor(0x2000000 + 8192, 16384)
            n = f.read_to_tensor(sub_tensor, file_offset=4096)
            self.assertEqual(n, 16384)
            self.assertEqual((tlib.reg_calls, tlib.unreg_calls), (1, 0))
            self.assertEqual(reads[-1], (slab.handle, 8192, 16384, 4096))

            ext_tensor = DummyTensor(0x3000000, 4096)
            n2 = f.read_to_tensor(ext_tensor, file_offset=0)
            self.assertEqual(n2, 4096)
            self.assertEqual((tlib.reg_calls, tlib.unreg_calls), (2, 1))
        self.assertEqual((tlib.reg_calls, tlib.unreg_calls), (2, 2))

    def test_check_error_jfs_init_int_first_arg(self):
        def jfs_init(*args):
            return 0

        with self.assertRaises(OSError) as ctx:
            jfs.check_error(0, jfs_init, (0, 0, b"myvol"))
        self.assertIn("myvol", str(ctx.exception))

    def test_device_io_unit_and_exact_size_tensor_vs_padded_arena(self):
        reads = []

        class IOUnitLib(FakeLib):
            def __init__(self):
                super().__init__()
                self.reg_calls = 0

            def jfs_device_io_unit(self, tid, h):
                return 4096

            def jfs_register_device_buffer(self, tid, h, ptr, size):
                self.reg_calls += 1
                return super().jfs_register_device_buffer(tid, h, ptr, size)

            def jfs_pread_device(self, tid, fd, handle, buf_off, length, file_off):
                reads.append((handle.value, buf_off.value, length.value, file_off.value))
                return length.value

        lib = IOUnitLib()
        cli = FakeClient(lib, 606)
        f = jfs.File(lib, 9, "/small.bin", "rb", jfs.MODE_READ, 8192, 0, client=cli)

        self.assertEqual(cli.device_io_unit(), 4096)
        self.assertEqual(cli.aligned_device_size(4000), 4096)
        self.assertEqual(cli.aligned_device_size(4096), 4096)
        self.assertEqual(cli.aligned_device_size(4097), 8192)
        self.assertEqual(cli.aligned_device_size(0), 0)

        exact_tensor = DummyTensor(0x4000000, 4000)
        with self.assertRaises(ValueError) as ctx:
            f.read_to_tensor(exact_tensor, file_offset=0)
        self.assertIn("aligned_device_size", str(ctx.exception))
        self.assertEqual(lib.reg_calls, 0)

        arena_sz = cli.aligned_device_size(4000)
        with cli.register_device_buffer(0x5000000, arena_sz) as arena:
            view = DummyTensor(0x5000000, 4000)
            n = f.read_to_tensor(view, file_offset=0)
            self.assertEqual(n, 4000)
            self.assertEqual(lib.reg_calls, 1)
            self.assertEqual(reads[-1], (arena.handle, 0, 4000, 0))

    def test_client_context_manager_preserves_cache_by_default(self):
        term_calls = []

        class TermLib(FakeLib):
            def jfs_term(self, tid, h, terminate):
                term_calls.append((h.value, int(terminate)))
                return 0

        cli = FakeClient(TermLib(), 707)
        with cli as entered:
            self.assertIs(entered, cli)
        self.assertEqual(cli.h, 0)
        self.assertEqual(term_calls, [(707, 0)])

    def test_xds_runtime_fuse_mount_resolution_and_dot_config(self):
        import json
        import tempfile
        from juicefs import xds_runtime as xrt

        with tempfile.TemporaryDirectory() as tmpdir:
            mp = os.path.join(tmpdir, "mnt_jfs")
            os.makedirs(os.path.join(mp, "models"), exist_ok=True)
            with open(os.path.join(mp, ".config"), "w", encoding="utf-8") as fh:
                json.dump({"Format": {"Name": "my-vol"}, "Subdir": "/ai-models", "Chunk": {"XDSService": "jfs_xds_auto"}}, fh)
            mounts_file = os.path.join(tmpdir, "mounts")
            with open(mounts_file, "w", encoding="utf-8") as fh:
                fh.write(f"/dev/nvme0n1 / ext4 rw 0 0\nJuiceFS:my-vol {mp} fuse.juicefs rw 0 0\n")

            self.assertEqual(
                xrt.resolve_jfs_path(os.path.join(mp, "models", "m.safetensors"), proc_mounts_path=mounts_file),
                ("/ai-models/models/m.safetensors", "my-vol", "jfs_xds_auto"),
            )
            self.assertIsNone(xrt.resolve_jfs_path("/tmp/not_on_jfs.safetensors", proc_mounts_path=mounts_file))
            self.assertEqual(
                xrt.resolve_jfs_path("jfs://volA/weights/model.safetensors", proc_mounts_path=mounts_file),
                ("/weights/model.safetensors", "volA", ""),
            )

    def test_safetensors_device_cross_file_batch_and_sync(self):
        from juicefs import safetensors as jst

        w0 = bytes((i * 13 + 7) & 0xFF for i in range(6000))
        w0b = bytes((i * 19 + 5) & 0xFF for i in range(6000))
        w1 = bytes((i * 29 + 3) & 0xFF for i in range(7000))
        w2 = bytes((i * 17 + 11) & 0xFF for i in range(5000))
        shard1 = _build_safetensors(
            {"l0.w": ("U8", (6000,), w0), "l0.b": ("U8", (6000,), w0b), "l0.empty": ("BF16", (0, 4), b""), "l1.w": ("BF16", (3500,), w1)},
            pad_spaces=3,
        )
        shard2 = _build_safetensors({"l2.w": ("F32", (1250,), w2)}, pad_spaces=1)  # odd data_base -> unaligned itemsize clone

        events = []
        FakeTorch, cli = _make_xds_mock_env(
            {"/model/s1.safetensors": shard1, "/model/s2.safetensors": shard2}, events=events
        )

        with self.assertRaises(ValueError):
            list(jst.iter_safetensors_device(cli, "/model", device="cpu", _torch=FakeTorch))

        # 1) Multi-fill splitting (16 KiB arena < 19 KiB shard1) + strict sync before reuse & unregister
        stats = {}
        loaded = jst.load_safetensors_device(cli, "/model", device="cuda:0", slab_size=16384, stats=stats, _torch=FakeTorch)
        self.assertEqual((loaded["l0.w"].tobytes(), loaded["l0.b"].tobytes(), loaded["l1.w"].tobytes(), loaded["l2.w"].tobytes()), (w0, w0b, w1, w2))
        self.assertEqual(loaded["l0.empty"].shape, (0, 4))
        self.assertEqual((cli.reg_count, cli.unreg_count), (1, 1))
        self.assertGreaterEqual(len(cli.batch_calls), 2)
        for _p, a_off, win_len in cli.dma_calls:
            self.assertEqual((a_off % 4096, win_len % 4096), (0, 0))
        self.assertEqual(events[events.index("unregister") - 1], "sync")
        self.assertEqual((stats["num_shards"], stats["num_tensors"]), (2, 5))

        # 2) Larger arena packs BOTH shards into ONE single cross-file pread_device_batch call
        cli.batch_calls.clear()
        loaded_cross = jst.load_safetensors_device(cli, "/model", device="cuda:0", slab_size=65536, _torch=FakeTorch)
        self.assertEqual(len(cli.batch_calls), 1)
        self.assertEqual(len(cli.batch_calls[0]), 2)
        self.assertEqual(loaded_cross["l2.w"].tobytes(), w2)

        # 3) filter_fn skips unwanted tensors & early break synchronizes cleanly before unregister
        self.assertEqual(list(jst.load_safetensors_device(cli, "/model", device="cuda:0", filter_fn=lambda n: n == "l2.w", _torch=FakeTorch)), ["l2.w"])
        events.clear()
        gen = jst.iter_safetensors_device(cli, "/model", device="cuda", slab_size=16384, _torch=FakeTorch)
        self.assertEqual((next(gen)[0], next(gen)[0]), ("l0.empty", "l0.w"))
        gen.close()
        self.assertEqual(events[events.index("unregister") - 1], "sync")

    def test_safetensors_safe_open_and_load_file_hook_routing_and_slicing(self):
        import struct
        import types
        from juicefs import safetensors as jst, xds_runtime as xrt

        vals = struct.pack("<16f", *[float(i) for i in range(16)])
        st_bytes = _build_safetensors({"mat": ("F32", (4, 4), vals)}, metadata={"format": "pt"})
        FakeTorch, cli = _make_xds_mock_env({"/model/a.safetensors": st_bytes})

        def orig_open(fn, framework="pt", device="cpu", **kw): return ("ORIG_OPEN", fn, device)
        def orig_load(fn, device="cpu", **kw): return {"orig": device}

        fake_st = types.ModuleType("fake_st")
        fake_st.safe_open = orig_open
        fake_st_torch = types.ModuleType("fake_st_torch")
        fake_st_torch.safe_open, fake_st_torch.load_file = orig_open, orig_load

        try:
            with jst.use_safetensors_xds(client=cli, mount_point="/mnt/jfs", target_device=None, arena_size=16384,
                                         _safetensors=fake_st, _safetensors_torch=fake_st_torch, _torch=FakeTorch):
                # Non-JuiceFS & CPU without target_device pass through untouched
                self.assertEqual(fake_st.safe_open("/tmp/x.safetensors", "pt", "cuda:0")[0], "ORIG_OPEN")
                self.assertEqual(fake_st.safe_open("/mnt/jfs/model/a.safetensors", "pt", "cpu")[0], "ORIG_OPEN")
                self.assertEqual(fake_st_torch.load_file("/mnt/jfs/model/a.safetensors", device="cpu"), {"orig": "cpu"})

                # GPU device routes to xDS automatically
                sd = fake_st_torch.load_file("/mnt/jfs/model/a.safetensors", device="cuda:0")
                self.assertEqual((str(sd["mat"].device), sd["mat"].tobytes()), ("cuda:0", vals))

                with fake_st.safe_open("/mnt/jfs/model/a.safetensors", framework="pt", device="cuda:0", backend="mmap") as sf:
                    self.assertIn(sf, {sf})
                    self.assertEqual((sf.keys(), sf.metadata()), (["mat"], {"format": "pt"}))
                    self.assertEqual(sf.get_tensor("mat").tobytes(), vals)
                    sl = sf.get_slice("mat")
                    self.assertEqual((sl.get_shape(), sl.get_dtype()), ([4, 4], "F32"))
                    self.assertEqual(sl[...].tobytes(), vals)
                    self.assertEqual(sl[1:3].tobytes(), struct.pack("<8f", *[float(i) for i in range(4, 12)]))
                    self.assertEqual(sl[1:3, 1:3].tobytes(), struct.pack("<4f", 5.0, 6.0, 9.0, 10.0))
                    self.assertEqual(sl[2].tobytes(), struct.pack("<4f", 8.0, 9.0, 10.0, 11.0))
                    self.assertEqual(sl[::2].tobytes(), struct.pack("<8f", 0, 1, 2, 3, 8, 9, 10, 11))

            # Explicit target_device redirects device="cpu" calls into VRAM
            with jst.use_safetensors_xds(client=cli, mount_point="/mnt/jfs", target_device="cuda:0", arena_size=16384,
                                         _safetensors=fake_st, _safetensors_torch=fake_st_torch, _torch=FakeTorch):
                with fake_st.safe_open("/mnt/jfs/model/a.safetensors", framework="pt", device="cpu") as sf:
                    t = sf.get_slice("mat")[...]
                    self.assertEqual((str(t.device), t.tobytes()), ("cuda:0", vals))

            self.assertIs(fake_st.safe_open, orig_open)
            self.assertIs(fake_st_torch.load_file, orig_load)
        finally:
            xrt.release_shared_arenas(cli)

    def test_vllm_weights_iterator_multi_shard_and_ep_filter(self):
        import struct
        from juicefs import vllm_loader as vl

        sh1 = _build_safetensors({
            "model.layers.0.mlp.experts.0.w1": ("F32", (4,), struct.pack("<4f", 1, 2, 3, 4)),
            "model.layers.0.mlp.experts.1.w1": ("F32", (4,), struct.pack("<4f", 5, 6, 7, 8)),
        })
        sh2 = _build_safetensors({"model.layers.0.self_attn.q_proj": ("F32", (4,), struct.pack("<4f", 9, 10, 11, 12))})
        FakeTorch, cli = _make_xds_mock_env({"/m/s1.safetensors": sh1, "/m/s2.safetensors": sh2}, current_dev=2)

        got = {}
        for name, tensor in vl.juicefs_xds_weights_iterator(
            ["/mnt/jfs/m/s2.safetensors", "/mnt/jfs/m/s1.safetensors"],
            client=cli, mount_point="/mnt/jfs", local_expert_ids={0}, _torch=FakeTorch,
        ):
            self.assertEqual(str(tensor.device), "cuda:2")
            got[name] = tensor.tobytes()

        self.assertEqual(set(got), {"model.layers.0.mlp.experts.0.w1", "model.layers.0.self_attn.q_proj"})
        self.assertEqual(got["model.layers.0.mlp.experts.0.w1"], struct.pack("<4f", 1, 2, 3, 4))
        self.assertEqual(got["model.layers.0.self_attn.q_proj"], struct.pack("<4f", 9, 10, 11, 12))

    def test_dcp_storage_reader_zip_parse_batch_dma_resharding_and_fallback(self):
        import struct
        import zipfile
        from concurrent.futures import Future
        from juicefs import dcp as jdcp

        def _torch_save_zip(cls_name, shape, strides, raw):
            buf = bytearray(b"\x80\x02ctorch._utils\n_rebuild_tensor_v2\n((X\x07\x00\x00\x00storage")
            buf += b"ctorch\n" + cls_name.encode() + b"\nX\x01\x00\x00\x000X\x03\x00\x00\x00cpuJ"
            buf += struct.pack("<i", len(raw) // 4) + b"tQJ\x00\x00\x00\x00("
            buf += b"".join(b"J" + struct.pack("<i", d) for d in shape) + b"t("
            buf += b"".join(b"J" + struct.pack("<i", s) for s in strides) + b"t\x89ccollections\nOrderedDict\n)RtR."
            out = io.BytesIO()
            with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("archive/data.pkl", bytes(buf))
                zf.writestr("archive/byteorder", "little")
                zf.writestr("archive/data/0", raw)
            return out.getvalue()

        t0_raw = struct.pack("<16f", *[float(i) for i in range(16)])
        t1_raw = struct.pack("<12f", *[float(100 + i) for i in range(12)])
        z0, z1 = _torch_save_zip("FloatStorage", (4, 4), (4, 1), t0_raw), _torch_save_zip("FloatStorage", (3, 4), (4, 1), t1_raw)
        FakeTorch, cli = _make_xds_mock_env({"/ckpt/__0_0.distcp": z0 + z1 + b"meta" + b"tiny"})
        try:
            from torch.distributed.checkpoint.planner import LoadItemType
            tensor_type, byte_io_type = LoadItemType.TENSOR, LoadItemType.BYTE_IO
        except ImportError:
            tensor_type, byte_io_type = "TENSOR", "BYTE_IO"

        class _SInfo:
            def __init__(self, rel, off, ln): self.relative_path, self.offset, self.length, self.transform_descriptors = rel, off, ln, None

        class _Req:
            def __init__(self, typ, sidx, offs, lens): self.type, self.storage_index, self.storage_offsets, self.lengths = typ, sidx, offs, lens

        class _Plan:
            def __init__(self, items): self.items = items

        dst0 = FakeTorch.empty((4, 4), dtype=FakeTorch.float32, device="cuda:0")
        dst1 = FakeTorch.empty((2, 2), dtype=FakeTorch.float32, device="cuda:0")
        committed, fallback_seen = [], []

        class _Planner:
            def resolve_tensor(self, req): return dst0 if req.storage_index == "k0" else dst1
            def commit_tensor(self, req, tensor): committed.append(req.storage_index)

        # Subclass to observe super().read_data() delegation for BYTE_IO and short non-ZIP fallback
        base_cls = jdcp.JuiceFSXDSStorageReader.__bases__[0]
        orig_super_read = getattr(base_cls, "read_data", None)

        def _fake_super_read(self_r, sub_plan, planner):
            fallback_seen.extend(r.storage_index for r in sub_plan.items)
            fut = Future()
            fut.set_result(None)
            return fut

        base_cls.read_data = _fake_super_read
        try:
            reader = jdcp.JuiceFSXDSStorageReader("/mnt/jfs/ckpt", client=cli, mount_point="/mnt/jfs", arena_size=65536, _torch=FakeTorch)
            reader.storage_data = {
                "k0": _SInfo("__0_0.distcp", 0, len(z0)),
                "k1": _SInfo("__0_0.distcp", len(z0), len(z1)),
                "k2": _SInfo("__0_0.distcp", len(z0) + len(z1), 4),
                "k3": _SInfo("__0_0.distcp", len(z0) + len(z1) + 4, 4),  # short (<22B) non-ZIP TENSOR item
            }
            plan = _Plan([
                _Req(tensor_type, "k0", (0, 0), (4, 4)),
                _Req(tensor_type, "k1", (1, 1), (2, 2)),
                _Req(byte_io_type, "k2", (), ()),
                _Req(tensor_type, "k3", (0, 0), (2, 2)),
            ])
            reader.read_data(plan, _Planner()).result()
        finally:
            if orig_super_read is None:
                delattr(base_cls, "read_data")
            else:
                base_cls.read_data = orig_super_read

        self.assertEqual(dst0.tobytes(), t0_raw)
        self.assertEqual(dst1.tobytes(), struct.pack("<4f", 105.0, 106.0, 109.0, 110.0))
        self.assertEqual((committed, fallback_seen), (["k0", "k1"], ["k2", "k3"]))
        self.assertEqual((reader.last_stats["xds_items"], reader.last_stats["fallback_items"]), (2, 2))
        self.assertEqual(len(cli.batch_calls), 1)

    def test_xds_runtime_rank_and_world_size_propagation(self):
        from unittest import mock
        from juicefs import xds_runtime as xrt

        created = []

        class _StubClient:
            def __init__(self, **kw):
                self.h = len(created) + 1
                self.kw = kw
                created.append(kw)

            def close(self, terminate=False):
                self.h = 0

        try:
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(xrt.resolve_xds_rank_world(), (0, 1))

            with mock.patch.dict(os.environ, {"LOCAL_RANK": "2", "LOCAL_WORLD_SIZE": "4"}, clear=True):
                self.assertEqual(xrt.resolve_xds_rank_world(), (2, 4))
                c_env = xrt.get_or_create_client(name="v", meta="m", xds_service="svc", client_factory=_StubClient)
                self.assertEqual((c_env.kw["xds_rank"], c_env.kw["xds_world_size"]), (2, 4))

            with mock.patch.dict(
                os.environ,
                {"LOCAL_RANK": "2", "LOCAL_WORLD_SIZE": "4", "JUICEFS_XDS_RANK": "0", "JUICEFS_XDS_WORLD_SIZE": "8"},
                clear=True,
            ):
                self.assertEqual(xrt.resolve_xds_rank_world(), (0, 8))
                self.assertEqual(xrt.resolve_xds_rank_world(xds_rank=3, xds_world_size=4), (3, 4))

            # Distinct ranks must not alias in _CLIENT_CACHE; invalid rank/world must raise.
            c0 = xrt.get_or_create_client(name="v", meta="m", xds_service="svc", xds_rank=0, xds_world_size=2, client_factory=_StubClient)
            c1 = xrt.get_or_create_client(name="v", meta="m", xds_service="svc", xds_rank=1, xds_world_size=2, client_factory=_StubClient)
            self.assertIsNot(c0, c1)
            self.assertEqual((c0.kw["xds_rank"], c1.kw["xds_rank"]), (0, 1))
            with self.assertRaises(ValueError):
                xrt.resolve_xds_rank_world(xds_rank=2, xds_world_size=2)
            with self.assertRaises(ValueError):
                xrt.resolve_xds_rank_world(xds_rank=-1, xds_world_size=2)
            with self.assertRaises(ValueError):
                xrt.resolve_xds_rank_world(xds_rank=0, xds_world_size=0)
        finally:
            xrt.shutdown_xds_runtime()

    def test_faulted_client_evicted_and_reconnected_in_runtime(self):
        from juicefs import xds_runtime as xrt

        class FaultLib(FakeLib):
            def __init__(self):
                super().__init__()
                self.faulted = False

            def jfs_device_fault(self, tid, h):
                if self.faulted:
                    raise OSError(110, "Connection timed out")
                return 0

        flib = FaultLib()
        fcli = FakeClient(flib, 808)
        self.assertTrue(fcli.device_healthy())
        flib.faulted = True
        self.assertFalse(fcli.device_healthy())

        created = []
        closed_terms = []

        class _PoolClient:
            def __init__(self, **kw):
                self.h = len(created) + 1
                self.healthy = True
                self.kw = kw
                created.append(self)

            def device_healthy(self):
                return self.healthy and self.h != 0

            def close(self, terminate=False):
                closed_terms.append((self.h, terminate))
                self.h = 0

        try:
            c1 = xrt.get_or_create_client(name="v", meta="m", xds_service="svc", client_factory=_PoolClient)
            self.assertIs(xrt.get_or_create_client(name="v", meta="m", xds_service="svc", client_factory=_PoolClient), c1)

            # Once faulted, get_or_create_client must terminate and replace the stale client.
            c1.healthy = False
            c2 = xrt.get_or_create_client(name="v", meta="m", xds_service="svc", client_factory=_PoolClient)
            self.assertIsNot(c2, c1)
            self.assertIn((1, True), closed_terms)
            self.assertEqual(len(created), 2)
        finally:
            xrt.shutdown_xds_runtime()
            self.assertIn((2, True), closed_terms)

    def test_xds_runtime_open_cache_default_and_bcache_passthrough(self):
        from unittest import mock
        from juicefs import xds_runtime as xrt

        captured = []

        class _CapClient:
            def __init__(self, **kw):
                self.h = len(captured) + 1
                self.kw = kw
                captured.append(kw)

            def close(self, terminate=False):
                self.h = 0

        try:
            with mock.patch.dict(os.environ, {}, clear=True):
                c_def = xrt.get_or_create_client(name="v", meta="m", xds_service="svc", client_factory=_CapClient)
                self.assertEqual(c_def.kw["open_cache"], "0")
                self.assertEqual(c_def.kw["cache_dir"], "memory")
                self.assertEqual(c_def.kw["cache_size"], "0")

            with mock.patch.dict(
                os.environ,
                {
                    "JUICEFS_XDS_OPEN_CACHE": "60s",
                    "JUICEFS_XDS_BCACHE_DIR": "/var/jfsCache",
                    "JUICEFS_XDS_BCACHE_SIZE": "10G",
                },
                clear=True,
            ):
                c_env = xrt.get_or_create_client(name="v", meta="m", xds_service="svc", client_factory=_CapClient)
                self.assertIsNot(c_env, c_def)
                self.assertEqual(c_env.kw["open_cache"], "60s")
                self.assertEqual(c_env.kw["cache_dir"], "/var/jfsCache")
                self.assertEqual(c_env.kw["cache_size"], "10G")

            c_exp = xrt.get_or_create_client(
                name="v", meta="m", xds_service="svc",
                open_cache="120s", cache_dir="/mnt/cache", cache_size="4G",
                client_factory=_CapClient,
            )
            self.assertEqual((c_exp.kw["open_cache"], c_exp.kw["cache_dir"], c_exp.kw["cache_size"]), ("120s", "/mnt/cache", "4G"))
        finally:
            xrt.shutdown_xds_runtime()

    @unittest.skipUnless(hasattr(os, "fork"), "POSIX fork required")
    def test_fork_safety_child_does_not_touch_parent_handles_or_deadlock(self):
        from juicefs import xds_runtime as xrt

        class TrackForkLib(FakeLib):
            def __init__(self):
                super().__init__()
                self.child_calls = []

            def jfs_unregister_device_buffer(self, tid, h, handle):
                self.child_calls.append("unreg")
                return super().jfs_unregister_device_buffer(tid, h, handle)

            def jfs_term(self, tid, h, terminate):
                self.child_calls.append("term")
                return 0

        lib = TrackForkLib()
        cli = FakeClient(lib, 909)
        cli._pid = os.getpid()
        buf = cli.register_device_buffer(0x100000, 4096)
        fobj = jfs.File(lib, 11, "/fork.bin", "rb", jfs.MODE_READ, 4096, 0, client=cli)

        with xrt._POOL_LOCK:
            xrt._CLIENT_CACHE[("fork_test",)] = cli

        old_loaded_pid = jfs._LIBJFS_LOADED_PID
        jfs._LIBJFS_LOADED_PID = os.getpid()
        try:
            pid = os.fork()
            if pid == 0:
                code = 0
                try:
                    # 1. Runtime caches were cleared in child without calling parent close/unregister.
                    assert not xrt._CLIENT_CACHE, f"expected empty _CLIENT_CACHE in child, got {xrt._CLIENT_CACHE}"
                    assert not lib.child_calls, f"unexpected parent lib calls on fork: {lib.child_calls}"
                    # 2. Using parent Client or loading JuiceFSLib after parent init raises RuntimeError.
                    for fn in (
                        lambda: cli.register_device_buffer(0x200000, 4096),
                        lambda: cli.pread_device_batch([(1, 0, buf, 0, 4096)]),
                        lambda: fobj.pread_device(buf, length=4096),
                        lambda: fobj.read_device(buf, length=4096),
                        lambda: jfs.JuiceFSLib(),
                    ):
                        try:
                            fn()
                            code = 2
                        except RuntimeError:
                            pass
                    # 3. Closing inherited handles in child is a safe no-op and never touches parent lib.
                    buf.close()
                    cli.close(terminate=True)
                    xrt.shutdown_xds_runtime()
                    assert not lib.child_calls, f"child close invoked parent lib: {lib.child_calls}"
                except Exception:
                    code = 1
                os._exit(code)

            _, status = os.waitpid(pid, 0)
            self.assertTrue(os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"fork child failed: status={status}")
            # Parent handle & buffer remain intact and clean up normally.
            self.assertFalse(buf.closed)
            buf.close()
            self.assertEqual(lib.unregister_calls, 1)
        finally:
            jfs._LIBJFS_LOADED_PID = old_loaded_pid
            xrt._CLIENT_CACHE.pop(("fork_test",), None)

    def test_resolve_and_sync_device_backend_agnostic(self):
        from juicefs import xds_runtime as xrt

        class _Dev:
            def __init__(self, spec, idx=None):
                if isinstance(spec, _Dev):
                    self.type, self.index = spec.type, spec.index if idx is None else idx
                else:
                    p = str(spec).split(":")
                    self.type, self.index = p[0], int(p[1]) if len(p) > 1 else idx

            def __str__(self):
                return f"{self.type}:{self.index}" if self.index is not None else self.type

        # 1) PyTorch torch.accelerator path works for arbitrary non-CUDA accelerator types.
        sync_log = []

        class _AccelTorch:
            class accelerator:
                @staticmethod
                def is_available(): return True
                @staticmethod
                def current_accelerator(): return _Dev("xpu")
                @staticmethod
                def current_device_index(): return 3
                @staticmethod
                def synchronize(dev=None): sync_log.append(str(dev))

            @staticmethod
            def device(spec, idx=None): return _Dev(spec, idx)

        self.assertEqual(str(xrt.resolve_torch_device(_AccelTorch, None)), "xpu:3")
        self.assertEqual(str(xrt.resolve_torch_device(_AccelTorch, 1)), "xpu:1")
        self.assertEqual(str(xrt.resolve_torch_device(_AccelTorch, "xpu")), "xpu:3")
        xrt.sync_device(_AccelTorch, xrt.resolve_torch_device(_AccelTorch, None))
        self.assertEqual(sync_log, ["xpu:3"])

        # 2) Fallback path discovers arbitrary backend modules (e.g. npu) without hardcoding vendor names.
        fallback_sync = []

        class _NpuTorch:
            class npu:
                @staticmethod
                def is_available(): return True
                @staticmethod
                def current_device(): return 2
                @staticmethod
                def synchronize(dev=None): fallback_sync.append(str(dev))

            @staticmethod
            def device(spec, idx=None): return _Dev(spec, idx)

        self.assertEqual(str(xrt.resolve_torch_device(_NpuTorch, None)), "npu:2")
        self.assertEqual(str(xrt.resolve_torch_device(_NpuTorch, 0)), "npu:0")
        self.assertEqual(str(xrt.resolve_torch_device(_NpuTorch, "npu")), "npu:2")
        xrt.sync_device(_NpuTorch, xrt.resolve_torch_device(_NpuTorch, "npu"))
        self.assertEqual(fallback_sync, ["npu:2"])


if __name__ == "__main__":
    unittest.main()
