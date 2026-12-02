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


if __name__ == "__main__":
    unittest.main()
