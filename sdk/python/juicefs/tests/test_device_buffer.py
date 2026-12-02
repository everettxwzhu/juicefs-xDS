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
            # Unaligned start 14335, len 12000 -> aligned [12288, 28672) len=16384, pad=2047
            valid, pad, win = f.pread_device_aligned_window(buf, length=12000, file_offset=14335, buf_offset=0)
            self.assertEqual((valid, pad, win), (12000, 2047, 16384))
            self.assertEqual(calls[-1], (12288, 0, 16384))

            # Clamped at EOF (file_size=40000): start 35000, req 10000 -> aligned [32768, 45056) len=12288, pad=2232, n=7232 -> valid=5000
            valid, pad, win = f.pread_device_aligned_window(buf, length=10000, file_offset=35000, buf_offset=4096)
            self.assertEqual((valid, pad, win), (5000, 2232, 7232))
            self.assertEqual(calls[-1], (32768, 4096, 12288))

            # Reject unaligned buf_offset, non-power-of-2 alignment, and oversized window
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

        # Pre-register a 64 KiB slab at 0x2000000
        with cli.register_device_buffer(0x2000000, 65536) as slab:
            self.assertEqual((tlib.reg_calls, tlib.unreg_calls), (1, 0))
            sub_tensor = DummyTensor(0x2000000 + 8192, 16384)
            n = f.read_to_tensor(sub_tensor, file_offset=4096)
            self.assertEqual(n, 16384)
            # Reused open slab: ZERO extra register/unregister calls and exact relative offset!
            self.assertEqual((tlib.reg_calls, tlib.unreg_calls), (1, 0))
            self.assertEqual(reads[-1], (slab.handle, 8192, 16384, 4096))

            # Tensor outside the slab falls back to temporary register + unregister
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

        # Standalone exact-size 4000B tensor fails fast with clear ValueError BEFORE wasting a registration ref.
        exact_tensor = DummyTensor(0x4000000, 4000)
        with self.assertRaises(ValueError) as ctx:
            f.read_to_tensor(exact_tensor, file_offset=0)
        self.assertIn("aligned_device_size", str(ctx.exception))
        self.assertEqual(lib.reg_calls, 0)

        # 4000B sub-view inside a 4096B registered padded arena succeeds with zero extra register calls.
        arena_sz = cli.aligned_device_size(4000)
        with cli.register_device_buffer(0x5000000, arena_sz) as arena:
            view = DummyTensor(0x5000000, 4000)
            n = f.read_to_tensor(view, file_offset=0)
            self.assertEqual(n, 4000)
            self.assertEqual(lib.reg_calls, 1)
            self.assertEqual(reads[-1], (arena.handle, 0, 4000, 0))


if __name__ == "__main__":
    unittest.main()
