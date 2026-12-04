# encoding: utf-8
# JuiceFS, Copyright 2024 Juicedata, Inc.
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

import codecs
import errno
import grp
import io
import json
import locale
import os
import pwd
import sys
import six
import struct
import threading
import time
import weakref
from ctypes import *

# pkg/vfs/helpers.go
MODE_WRITE = 2
MODE_READ = 4

XATTR_CREATE = 1
XATTR_REPLACE = 2

def check_error(r, fn, args):
    if fn.__name__ == "jfs_init" and r == 0:
        raw_name = args[2] if len(args) > 2 else (args[0] if args else b'')
        name = raw_name.decode() if isinstance(raw_name, (bytes, bytearray)) else str(raw_name)
        e = OSError(f'JuiceFS initialized failed for {name}')
        e.errno = 1
        raise e
    elif r < 0:
        formatted_args = []
        for arg in args[2:]:
            if isinstance(arg, (bytes, bytearray)) and len(arg) > 1024:
                formatted_args.append(f'bytes(len={len(arg)})')
            else:
                formatted_args.append(repr(arg))

        e = OSError(f'call {fn.__name__} failed: [Errno {-r}] {os.strerror(-r)}: {formatted_args}')
        e.errno = -r
        raise e
    return r

class FileInfo(Structure):
    _fields_ = [
        ('inode', c_uint64),
        ('mode', c_uint32),
        ('uid', c_uint32),
        ('gid', c_uint32),
        ('atime', c_uint32),
        ('mtime', c_uint32),
        ('ctime', c_uint32),
        ('nlink', c_uint32),
        ('length', c_uint64),
    ]

class DeviceReadReq(Structure):
    _fields_ = [
        ('fd', c_int32),
        ('file_offset', c_int64),
        ('buf_handle', c_uint64),
        ('buf_offset', c_uint64),
        ('length', c_uint64),
        ('bytes_read', c_int64),
    ]

_DEV_READ_REQ_STRUCT = struct.Struct('@iqQQQq')
_DEV_READ_REQ_SIZE = _DEV_READ_REQ_STRUCT.size
_DEV_READ_REQ_PACK_INTO = _DEV_READ_REQ_STRUCT.pack_into
_DEV_READ_REQ_PTR = POINTER(DeviceReadReq)
assert _DEV_READ_REQ_SIZE == sizeof(DeviceReadReq) and DeviceReadReq.bytes_read.offset == 40
_BATCH_TLS = threading.local()
_BATCH_TLS_MAX_BYTES = 4 << 20

def _extract_device_memory(obj, size=None):
    """Extract (dev_ptr, byte_size) via duck-typing without importing any vendor accelerator SDK."""
    if isinstance(obj, int):
        if size is None or int(size) <= 0:
            raise ValueError('size must be a positive integer when passing a raw device address')
        return obj, int(size)

    data_ptr = getattr(obj, 'data_ptr', None)
    if callable(data_ptr):
        dev = getattr(obj, 'device', None)
        if dev is not None:
            dev_type = getattr(dev, 'type', None)
            if (isinstance(dev_type, str) and dev_type.lower() == 'cpu') or (
                isinstance(dev, str) and dev.lower().split(':')[0] == 'cpu'
            ):
                raise ValueError('device tensor must reside in accelerator memory, not cpu')
        is_contig = getattr(obj, 'is_contiguous', None)
        if callable(is_contig) and not is_contig():
            raise ValueError('device tensor must be contiguous')
        ptr = int(data_ptr())
        cap = None
        numel = getattr(obj, 'numel', None)
        elem_size = getattr(obj, 'element_size', None)
        if callable(numel) and callable(elem_size):
            cap = int(numel()) * int(elem_size())
        elif hasattr(obj, 'nbytes'):
            cap = int(obj.nbytes)
        if size is None:
            if cap is None:
                raise ValueError('cannot infer byte size from object; pass size explicitly')
            size = cap
        else:
            size = int(size)
            if cap is not None and size > cap:
                raise ValueError(f'requested size {size} exceeds device object capacity {cap}')
        if size <= 0:
            raise ValueError('device buffer size must be positive')
        return ptr, size

    iface = getattr(obj, '__cuda_array_interface__', None)
    if isinstance(iface, dict):
        data_desc = iface['data']
        ptr = int(data_desc[0])
        if len(data_desc) >= 2 and bool(data_desc[1]):
            raise ValueError('device array is read-only and cannot be used as a DMA destination')
        shape = iface['shape']
        typestr = iface['typestr']
        itemsize = int(typestr[2:])
        strides = iface.get('strides')
        if strides is not None:
            expected = []
            acc = itemsize
            for dim in reversed(shape):
                expected.append(acc)
                acc *= dim
            if tuple(strides) != tuple(reversed(expected)):
                raise ValueError('device array must be C-contiguous')
        cap = itemsize
        for dim in shape:
            cap *= dim
        if size is None:
            size = cap
        else:
            size = int(size)
            if size > cap:
                raise ValueError(f'requested size {size} exceeds device array capacity {cap}')
        if size <= 0:
            raise ValueError('device buffer size must be positive')
        return ptr, size

    raise TypeError(f'unsupported device memory object: {type(obj).__name__}')


_QUARANTINED_LOCK = threading.Lock()
# Retains backing tensor/array owners for device buffer registrations whose native unregister
# failed (e.g. uncompleted DMA) so GC/allocators cannot recycle memory while DMA may still run.
_QUARANTINED_OWNERS = {}
# PID that loaded libjfs (Go runtime + xDS SHM threads are not fork-safe once initialized).
_LIBJFS_LOADED_PID = None


def _reset_jfs_after_fork():
    global _QUARANTINED_LOCK
    _QUARANTINED_LOCK = threading.Lock()
    _QUARANTINED_OWNERS.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_jfs_after_fork)


def _check_not_forked(owner_pid):
    if owner_pid is not None and owner_pid != os.getpid():
        raise RuntimeError(
            "JuiceFS libjfs/xDS cannot be used across os.fork() after initialization in the parent "
            "process; use the 'spawn' start method or initialize JuiceFS inside the child process."
        )


def _quarantine_owner(handle, owner):
    if owner is not None:
        with _QUARANTINED_LOCK:
            _QUARANTINED_OWNERS[int(handle)] = owner


def _release_quarantined_owner(handle):
    with _QUARANTINED_LOCK:
        _QUARANTINED_OWNERS.pop(int(handle), None)


class DeviceBuffer(object):
    """A registered accelerator device memory region backed by xDS P2P DMA.

    When registered from a tensor/array object, DeviceBuffer retains a strong reference
    to that owner until unregister succeeds so the backing memory cannot be garbage-collected
    or recycled by an allocator while registered. If unregister fails during finalization or
    Client.close(), the owner is transferred to a process-level quarantine until confirmed free.

    Synchronization contract: callers must ensure no conflicting accelerator kernels access
    the target byte range while a device read is in flight (synchronize prior device writes
    before submitting reads, and consume the buffer only after the blocking read returns).
    """
    def __init__(self, client, handle, ptr, size, owner=None):
        self._client = client
        self._owner = owner
        self._pid = getattr(client, '_pid', None)
        self.handle = int(handle)
        self.ptr = int(ptr)
        self.size = int(size)
        self.closed = False
        self._quarantined = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _quarantine(self):
        self._quarantined = True
        _quarantine_owner(self.handle, self._owner)

    def close(self):
        """Unregister this device buffer from xDS. Propagates OSError on failure so caller can retry."""
        if self.closed:
            return
        if self._pid is not None and self._pid != os.getpid():
            # Forked child must never issue control RPCs on the parent's xDS session.
            self.closed = True
            self._owner = None
            return
        if self._client is not None and getattr(self._client, 'h', 0):
            self._client.lib.jfs_unregister_device_buffer(
                c_int64(_tid()), c_int64(self._client.h), c_uint64(self.handle)
            )
            _release_quarantined_owner(self.handle)
            self._quarantined = False
            self.closed = True
            self._owner = None
            return
        # Client handle is already closed without confirmed unregister: quarantine owner.
        if self._owner is not None:
            self._quarantine()
        self.closed = True
        self._owner = None

    def __del__(self):
        if self.closed:
            return
        try:
            self.close()
        except Exception:
            self._quarantine()

def _tid():
    return threading.current_thread().ident

def _bin(s):
    return six.ensure_binary(s)

def unpack(fmt, buf):
    if not fmt.startswith("!"):
        fmt = "!" + fmt
    return struct.unpack(fmt, buf[: struct.calcsize(fmt)])


class JuiceFSLib(object):
    def __init__(self):
        global _LIBJFS_LOADED_PID
        _check_not_forked(_LIBJFS_LOADED_PID)
        if sys.platform == "win32":
            _ext = "dll"
        elif sys.platform == "darwin":
            _ext = "dylib"
        else:
            _ext = "so"
        self.lib = cdll.LoadLibrary(os.path.join(os.path.dirname(__file__), f"libjfs.{_ext}"))
        _LIBJFS_LOADED_PID = os.getpid()

    def __getattr__(self, n):
        fn = getattr(self.lib, n)
        if n in ("jfs_init", "jfs_lseek", "jfs_device_io_unit", "jfs_register_device_buffer", "jfs_pread_device", "jfs_read_device"):
            fn.restype = c_int64
            fn.errcheck = check_error
        elif n.startswith("jfs"):
            fn.restype = c_int32
            fn.errcheck = check_error
        setattr(self, n, fn)
        return fn

class Client(object):
    """A JuiceFS client."""
    def __init__(self, name, meta, *, bucket="", storage_class="", read_only=False, no_session=False, no_bgjob=True,
                 open_cache="0", backup_meta="3600", backup_skip_trash=False, heartbeat="12", session_timeout="0",
                 cache_dir="memory", cache_size="100M", free_space_ratio="0.1", cache_partial_only=False,
                 verify_cache_checksum="extend", cache_eviction="2-random", cache_scan_interval="3600", cache_expire="0",
                 writeback=False, buffer_size="300M", prefetch=1, max_readahead="0", upload_limit="0",
                 download_limit="0", max_uploads=20, max_deletes=10, skip_dir_nlink=20, skip_dir_mtime="100ms",
                 io_retries=10, get_timeout="5", put_timeout="60", fast_resolve=False, attr_cache="1s",
                 entry_cache="0s", dir_entry_cache="1s", debug=False, no_usage_report=False, access_log="",
                 push_gateway="", push_interval="10", push_auth="", push_labels="", push_graphite="", push_remote_write="",
                 push_remote_write_auth="", xds_service="", xds_cache_size="0", xds_rank=0, xds_world_size=1, xds_queue_depth=64):
        self.lib = JuiceFSLib()
        kwargs = {}
        kwargs["meta"] = meta
        kwargs["bucket"] = bucket
        kwargs["storageClass"] = storage_class
        kwargs["readOnly"] = read_only
        kwargs["noSession"] = no_session
        kwargs["noBGJob"] = no_bgjob
        kwargs["openCache"] = open_cache
        kwargs["backupMeta"] = backup_meta
        kwargs["backupSkipTrash"] = backup_skip_trash
        kwargs["heartbeat"] = heartbeat
        kwargs["sessionTimeout"] = session_timeout
        kwargs["cacheDir"] = cache_dir
        kwargs["cacheSize"] = cache_size
        kwargs["freeSpace"] = free_space_ratio
        kwargs["autoCreate"] = True
        kwargs["cacheFullBlock"] = not cache_partial_only
        kwargs["cacheChecksum"] = verify_cache_checksum
        kwargs["cacheEviction"] = cache_eviction
        kwargs["cacheScanInterval"] = cache_scan_interval
        kwargs["cacheExpire"] = cache_expire
        kwargs["writeback"] = writeback
        kwargs["memorySize"] = buffer_size
        kwargs["prefetch"] = prefetch
        kwargs["readahead"] = max_readahead
        kwargs["uploadLimit"] = upload_limit
        kwargs["downloadLimit"] = download_limit
        kwargs["maxUploads"] = max_uploads
        kwargs["maxDeletes"] = max_deletes
        kwargs["skipDirNlink"] = skip_dir_nlink
        kwargs["skipDirMtime"] = skip_dir_mtime
        kwargs["ioRetries"] = io_retries
        kwargs["getTimeout"] = get_timeout
        kwargs["putTimeout"] = put_timeout
        kwargs["fastResolve"] = fast_resolve
        kwargs["attrTimeout"] = attr_cache
        kwargs["entryTimeout"] = entry_cache
        kwargs["dirEntryTimeout"] = dir_entry_cache
        kwargs["debug"] = debug
        kwargs["noUsageReport"] = no_usage_report
        kwargs["accessLog"] = access_log
        kwargs["pushGateway"] = push_gateway
        kwargs["pushInterval"] = push_interval
        kwargs["pushAuth"] = push_auth
        kwargs["pushLabels"] = push_labels
        kwargs["pushGraphite"] = push_graphite
        kwargs["pushRemoteWrite"] = push_remote_write
        kwargs["pushRemoteWriteAuth"] = push_remote_write_auth
        kwargs["xdsService"] = xds_service
        kwargs["xdsCacheSize"] = xds_cache_size
        kwargs["xdsRank"] = int(xds_rank)
        kwargs["xdsWorldSize"] = int(xds_world_size)
        kwargs["xdsQueueDepth"] = int(xds_queue_depth)
        kwargs["caller"] = 1

        self.umask = os.umask(0)
        os.umask(self.umask)
        user = pwd.getpwuid(os.geteuid())
        groups = [grp.getgrgid(gid).gr_name for gid in os.getgrouplist(user.pw_name, user.pw_gid)]
        superuser = pwd.getpwuid(0)
        # Preserve the legacy GID mapping without granting superuser access to the group.
        supergids = os.getgrouplist(superuser.pw_name, superuser.pw_gid)
        kwargs["rootGroup"] = ''.join(grp.getgrgid(gid).gr_name for gid in supergids)
        jsonConf = json.dumps(kwargs, sort_keys=True)
        self.h = self.lib.jfs_init(0, 0, name.encode(), jsonConf.encode(), user.pw_name.encode(), ','.join(groups).encode(), superuser.pw_name.encode(), b'')
        self._pid = os.getpid()
        self._dev_bufs = weakref.WeakSet()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close(terminate=False)

    def __del__(self):
        try:
            self.close(terminate=False)
        except Exception:
            pass

    def close(self, terminate=False):
        """Close the JuiceFS client.
        
        Args:
            terminate: If True, fully close the filesystem and stop
                       background goroutines. If False (default), only
                       flush and keep the filesystem cached for reuse.
        """
        if hasattr(self, 'h') and self.h:
            if getattr(self, '_pid', None) not in (None, os.getpid()):
                # Never touch parent Go runtime / xDS control socket from a forked child.
                self.h = 0
                return
            unreg_err = None
            for buf in list(getattr(self, '_dev_bufs', ())):
                if not buf.closed:
                    try:
                        buf.close()
                    except OSError as e:
                        buf._quarantine()
                        if unreg_err is None:
                            unreg_err = e
            try:
                self.lib.jfs_term(c_int64(_tid()), c_int64(self.h), 1 if terminate else 0)
            except OSError:
                for buf in list(getattr(self, '_dev_bufs', ())):
                    if not buf.closed:
                        buf._quarantine()
                raise
            self.h = 0
            if unreg_err is not None:
                raise unreg_err

    def stat(self, path):
        """Get the status of a file or a directory."""
        fi = FileInfo()
        self.lib.jfs_stat(c_int64(_tid()), c_int64(self.h), _bin(path), byref(fi))
        return os.stat_result((fi.mode, fi.inode, 0, fi.nlink, fi.uid, fi.gid, fi.length, fi.atime, fi.mtime, fi.ctime))

    def exists(self, path):
        """Check if a file exists."""
        try:
            self.stat(path)
            return True
        except OSError as e:
            return False

    def open(self, path, mode='r', buffering=-1, encoding=None, errors=None):
        """Open a file, returns a filelike object."""
        if len(mode) != len(set(mode)):
            raise ValueError(f'invalid mode: {mode}')
        flag = 0
        cnt = 0
        for c in mode:
            if c in 'rwxa':
                cnt += 1
                if c == 'r':
                    flag |= MODE_READ
                else:
                    flag |= MODE_WRITE
            elif c == '+':
                flag |= MODE_READ | MODE_WRITE
            elif c not in 'tb':
                raise ValueError(f'invalid mode: {mode}')
        if cnt != 1:
            raise ValueError('must have exactly one of create/read/write/append mode')
        if 'b' in mode:
            if 't' in mode:
                raise ValueError("can't have text and binary mode at once")
            if encoding:
                raise ValueError("binary mode doesn't take an encoding argument")
            if errors:
                raise ValueError("binary mode doesn't take an errors argument")
        else:
            if not encoding:
                encoding = locale.getpreferredencoding(False).lower()
            if not errors:
                errors = 'strict'
            codecs.lookup(encoding)

        size = 0
        if 'x' in mode:
            fd = self.lib.jfs_create(c_int64(_tid()), c_int64(self.h), _bin(path), c_uint16(0o666), c_uint16(self.umask))
        else:
            try:
                sz = c_uint64()
                fd = self.lib.jfs_open_posix(c_int64(_tid()), c_int64(self.h), _bin(path), byref(sz), c_int32(flag))
                if 'w' in mode:
                    self.lib.jfs_ftruncate(c_int64(_tid()), fd, c_uint64(0))
                else:
                    size = sz.value
            except OSError as e:
                if e.errno != errno.ENOENT:
                    raise e
                if 'r' in mode:
                    raise FileNotFoundError(e)
                fd = self.lib.jfs_create(c_int64(_tid()), c_int64(self.h), _bin(path), c_uint16(0o666), c_uint16(self.umask))
        return File(self.lib, fd, path, mode, flag, size, buffering, encoding, errors, client=self)

    def truncate(self, path, size):
        """Truncate a file to a specified size."""
        self.lib.jfs_truncate(c_int64(_tid()), c_int64(self.h), _bin(path), c_uint64(size))

    def remove(self, path):
        """Remove a file."""
        self.lib.jfs_delete(c_int64(_tid()), c_int64(self.h), _bin(path))

    def mkdir(self, path, mode=0o777):
        """Create a directory."""
        self.lib.jfs_mkdir(c_int64(_tid()), c_int64(self.h), _bin(path), c_uint16(mode&0o777), c_uint16(self.umask))

    def makedirs(self, path, mode=0o777, exist_ok=False):
        """Create a directory and all its parent components if they do not exist."""
        self.lib.jfs_mkdirAll(c_int64(_tid()), c_int64(self.h), _bin(path), c_uint16(mode&0o777), c_uint16(self.umask), c_bool(exist_ok))

    def rmdir(self, path):
        """Remove a directory. The directory must be empty."""
        self.lib.jfs_rmdir(c_int64(_tid()), c_int64(self.h), _bin(path))

    def rename(self, old, new):
        """Rename the file or directory old to new."""
        self.lib.jfs_rename0(c_int64(_tid()), c_int64(self.h), _bin(old), _bin(new), c_uint32(0))

    def listdir(self, path, detail=False):
        """Return a list containing the names of the entries in the directory given by path."""
        buf = c_void_p()
        size = c_int64()

        self.lib.jfs_listdir2(c_int64(_tid()), c_int64(self.h), _bin(path), bool(detail), byref(buf), byref(size))
        data = string_at(buf, size.value)
        infos = []
        pos = 0
        while pos < len(data):
            nlen, = unpack("H", data[pos:pos+2])
            pos += 2
            name = six.ensure_str(data[pos : pos + nlen], errors='replace')
            pos += nlen
            if detail:
                mode, inode, nlink, uid, gid, length, atime, mtime, ctime = \
                    unpack("IQIIIQIII", data[pos:pos+44])
                infos.append((name, os.stat_result((mode, inode, 0, nlink, uid, gid, length, atime, mtime, ctime))))
                pos += 44
            else:
                infos.append(name)
        self.lib.free(buf)
        return sorted(infos)

    def chmod(self, path, mode):
        """Change the mode of a file."""
        self.lib.jfs_chmod(c_int64(_tid()), c_int64(self.h), _bin(path), c_uint16(mode))

    def chown(self, path, uid, gid):
        """Change the owner and group id of a file."""
        self.lib.jfs_chown(c_int64(_tid()), c_int64(self.h), _bin(path), c_uint32(uid), c_uint32(gid))

    def link(self, src, dst):
        """Create a hard link to a file."""
        self.lib.jfs_link(c_int64(_tid()), c_int64(self.h), _bin(src), _bin(dst))

    def lstat(self, path):
        """Like stat(), but do not follow symbolic links."""
        info = FileInfo()
        self.lib.jfs_lstat(c_int64(_tid()), c_int64(self.h), _bin(path), byref(info))
        return os.stat_result((info.mode, info.inode, 0, info.nlink, info.uid, info.gid, info.length, info.atime, info.mtime, info.ctime))

    def readlink(self, path):
        """Return a string representing the path to which the symbolic link points."""
        buf = bytes(1<<16)
        n = self.lib.jfs_readlink(c_int64(_tid()), c_int64(self.h), _bin(path), buf, c_int32(len(buf)))
        return buf[:n].decode()

    def symlink(self, src, dst):
        """Create a symbolic link."""
        self.lib.jfs_symlink(c_int64(_tid()), c_int64(self.h), _bin(src), _bin(dst))

    def unlink(self, path):
        """Remove a file."""
        self.lib.jfs_unlink(c_int64(_tid()), c_int64(self.h), _bin(path))

    def rmr(self, path):
        """Remove a directory and all its contents recursively."""
        self.lib.jfs_rmr(c_int64(_tid()), c_int64(self.h), _bin(path))

    def utime(self, path, times=None):
        """Set the access and modified times of a file."""
        if not times:
            now = time.time()
            times = (now, now)
        self.lib.jfs_utime(c_int64(_tid()), c_int64(self.h), _bin(path), c_int64(int(times[1]*1000)), c_int64(int(times[0]*1000)))

    def walk(self, top, topdown=True, onerror=None, followlinks=False):
        raise NotImplementedError

    def getxattr(self, path, name):
        """Get an extended attribute on a file."""
        size = 64 << 10 # XattrSizeMax
        buf = bytes(size)
        size = self.lib.jfs_getXattr(c_int64(_tid()), c_int64(self.h), _bin(path), _bin(name), buf, c_int32(size))
        return buf[:size]

    def listxattr(self, path):
        """List extended attributes on a file."""
        buf = c_void_p()
        size = c_int64()
        self.lib.jfs_listXattr2(c_int64(_tid()), c_int64(self.h), _bin(path), byref(buf), byref(size))
        data = string_at(buf, size.value).decode()
        self.lib.free(buf)
        if not data:
            return []
        return data.split('\0')[:-1]

    def setxattr(self, path, name, value, flags=0):
        """Set an extended attribute on a file."""
        value = _bin(value)
        self.lib.jfs_setXattr(c_int64(_tid()),  c_int64(self.h), _bin(path), _bin(name), value, c_int32(len(value)), c_int32(flags))

    def removexattr(self, path, name):
        """Remove an extended attribute from a file."""
        self.lib.jfs_removeXattr(c_int64(_tid()), c_int64(self.h), _bin(path), _bin(name))

    def clone(self, src, dst, preserve=False):
        """Clone a file or directory."""
        self.lib.jfs_clone(c_int64(_tid()), c_int64(self.h), _bin(src), _bin(dst), c_bool(preserve))

    def set_quota(self, path, capacity=0, inodes=0, create=False, strict=False):
        """Set the quota of a directory."""
        self._quota(0, path, capacity, inodes, create=create, strict=strict)

    def get_quota(self, path):
        """Get the quota of a directory."""
        return self._quota(1, path)

    def del_quota(self, path):
        """Delete the quota of a directory."""
        self._quota(2, path)

    def list_quota(self):
        """List the quota of all directories."""
        return self._quota(3)

    def check_quota(self, path, repair=False, strict=False):
        """Check the quota of a directory."""
        return self._quota(4, path, repair=repair, strict=strict)

    def _quota(self, cmd, path="", capacity=0, inodes=0, create=False, repair=False, strict=False):
        """Get the quota of a directory."""
        buf = c_void_p()
        n = self.lib.jfs_quota(c_int64(_tid()), c_int64(self.h), _bin(path), c_uint8(cmd), c_uint64(capacity), c_uint64(inodes), c_bool(strict), c_bool(repair), c_bool(create), byref(buf))
        data = string_at(buf, n)
        res = json.loads(str(data, encoding='utf-8'))
        self.lib.free(buf)
        return res

    def info(self, path, recursive=False, strict=False):
        """Get the information of a file or a directory."""
        buf = c_void_p()
        n = self.lib.jfs_info(c_int64(_tid()), c_int64(self.h), _bin(path), byref(buf), c_bool(recursive), c_bool(strict))
        data = string_at(buf, n)
        res = json.loads(str(data, encoding='utf-8'))

        self.lib.free(buf)
        return res

    def summary(self, path, depth=0, entries=1):
        """Get the summary of a directory."""
        buf = c_void_p()

        n = self.lib.jfs_gettreesummary(c_int64(_tid()), c_int64(self.h), _bin(path), c_uint8(depth), c_uint8(entries), byref(buf))
        data = string_at(buf, n)
        res = json.loads(str(data, encoding='utf-8'))

        def parseSummary(entry, removefields):
            for f in removefields:
                entry.pop(f, None)

            if entry["Dirs"] == 0:
                entry.pop("Children", None)
            elif entry.get("Children") is not None:
                for v in entry["Children"]:
                    parseSummary(v, removefields)

        parseSummary(res, ["Inode", "Duration"])
        self.lib.free(buf)
        return res

    def warmup(self, paths, threads=10, evict=False, check=False, background=False, **kwargs):
        # numthreads=10, background=False, isEvict=False, isCheck=False,
        for k in kwargs:
            if k == 'numthreads':
                threads = kwargs[k]
            elif k == 'isEvict':
                evict = kwargs[k]
            elif k == 'isCheck':
                check = kwargs[k]
            else:
                raise TypeError(f"warmup() got an unexpected keyword argument '{k}'")

        """Warm up a file or a directory."""
        if type(paths) is not list:
            paths = [paths]

        buf = c_void_p()

        n = self.lib.jfs_warmup(c_int64(_tid()), c_int64(self.h), json.dumps(paths).encode(), c_int32(threads), c_bool(background), c_bool(evict), c_bool(check), byref(buf))
        res = json.loads(str(string_at(buf, n), encoding='utf-8'))
        self.lib.free(buf)
        return res

    def status(self, trash=False, session=0):
        """Get the status of the volume and client sessions."""
        buf = c_void_p()
        n = self.lib.jfs_status(c_int64(_tid()), c_int64(self.h), c_bool(trash), c_bool(session), byref(buf))
        res = json.loads(str(string_at(buf, n), encoding='utf-8'))
        self.lib.free(buf)
        return res

    def device_io_unit(self):
        """Return the active xDS DMA alignment unit in bytes (e.g. 4096).

        All device-memory read destinations require their backing DeviceBuffer registration to
        cover the I/O-unit-rounded end offset ``aligned_device_size(buf_offset + length)``.
        """
        unit = getattr(self, '_device_io_unit', 0)
        if unit > 0:
            return unit
        unit = int(self.lib.jfs_device_io_unit(c_int64(_tid()), c_int64(self.h)))
        self._device_io_unit = unit
        return unit

    def device_healthy(self):
        """Return False if the handle is closed or the underlying xDS session has faulted."""
        if not getattr(self, 'h', 0):
            return False
        fn = getattr(self.lib, 'jfs_device_fault', None)
        if fn is None:
            return True
        try:
            fn(c_int64(_tid()), c_int64(self.h))
            return True
        except OSError:
            return False

    def aligned_device_size(self, nbytes):
        """Return the minimum backing allocation/registration size for an xDS device buffer."""
        n = int(nbytes)
        if n < 0:
            raise ValueError('nbytes must be non-negative')
        if n == 0:
            return 0
        unit = self.device_io_unit()
        return ((n + unit - 1) // unit) * unit

    def register_device_buffer(self, dev_mem, size=None):
        """Register caller-owned accelerator memory (raw address or tensor-like object) with xDS.

        For best throughput and to avoid repeated control-plane registrations, allocate a long-lived
        padded arena of ``client.aligned_device_size(total_bytes)`` bytes, register it once, and
        read sub-views (including non-I/O-unit-sized tensors) into it via ``pread_device`` /
        ``read_to_tensor``.

        When dev_mem is a tensor/array object, the returned DeviceBuffer retains a reference to it
        until unregister succeeds. Callers must ensure no conflicting device kernels access the
        registered region while device reads are executing.
        """
        _check_not_forked(getattr(self, '_pid', None))
        ptr, nbytes = _extract_device_memory(dev_mem, size)
        handle = self.lib.jfs_register_device_buffer(c_int64(_tid()), c_int64(self.h), c_uint64(ptr), c_uint64(nbytes))
        owner = None if isinstance(dev_mem, int) else dev_mem
        buf = DeviceBuffer(self, handle, ptr, nbytes, owner=owner)
        if not hasattr(self, '_dev_bufs') or self._dev_bufs is None:
            self._dev_bufs = weakref.WeakSet()
        self._dev_bufs.add(buf)
        return buf

    def _find_registered_device_buffer(self, ptr, nbytes):
        """Return (DeviceBuffer, rel_offset) if [ptr, ptr+nbytes) lies inside an open registration."""
        bufs = getattr(self, '_dev_bufs', None)
        if not bufs:
            return None
        end = ptr + nbytes
        for buf in list(bufs):
            if not buf.closed and buf.ptr <= ptr and end <= buf.ptr + buf.size:
                return buf, ptr - buf.ptr
        return None

    def pread_device_batch(self, reqs):
        """Execute a batch of (file_obj, file_offset, dev_buf, buf_offset, length) device reads.

        Callers must ensure no conflicting accelerator kernels access the destination ranges
        before submission and consume the destination only after this call returns.
        """
        _check_not_forked(getattr(self, '_pid', None))
        req_list = reqs if isinstance(reqs, (list, tuple)) else list(reqs)
        n = len(req_list)
        if n == 0:
            return []

        req_sz = _DEV_READ_REQ_SIZE
        need = n * req_sz
        buf = getattr(_BATCH_TLS, 'buf', None)
        if buf is None or len(buf) < need:
            buf = bytearray(need)
            if need <= _BATCH_TLS_MAX_BYTES:
                _BATCH_TLS.buf = buf

        pack_into = _DEV_READ_REQ_PACK_INTO
        last_fobj = None
        last_fd = 0
        last_buf = None
        last_handle = 0
        flushed_files = None
        off = 0

        for fobj, file_off, dev_buf, buf_off, length in req_list:
            if fobj is last_fobj:
                fd = last_fd
            else:
                if isinstance(fobj, File):
                    raw_f = fobj._file
                    raw_f._check_closed()
                    if not raw_f.readable():
                        raise io.UnsupportedOperation('not readable')
                    if raw_f._client is not None and raw_f._client is not self:
                        raise ValueError('file belongs to a different Client')
                    if raw_f.writable() and fobj.raw_io is not raw_f:
                        if flushed_files is None:
                            flushed_files = set()
                        fid = id(fobj)
                        if fid not in flushed_files:
                            fobj.io.flush()
                            flushed_files.add(fid)
                    fd = raw_f.fd
                elif isinstance(fobj, _File):
                    fobj._check_closed()
                    if not fobj.readable():
                        raise io.UnsupportedOperation('not readable')
                    if fobj._client is not None and fobj._client is not self:
                        raise ValueError('file belongs to a different Client')
                    fd = fobj.fd
                else:
                    fd = int(fobj)
                last_fobj = fobj
                last_fd = fd

            if dev_buf is last_buf:
                handle = last_handle
            else:
                if isinstance(dev_buf, DeviceBuffer):
                    if dev_buf.closed:
                        raise ValueError('device buffer is closed')
                    if dev_buf._client is not self:
                        raise ValueError('device buffer belongs to a different Client')
                    handle = dev_buf.handle
                else:
                    handle = int(dev_buf)
                last_buf = dev_buf
                last_handle = handle

            if file_off < 0 or buf_off < 0 or length < 0:
                raise ValueError('length, buf_offset, and file_offset must be non-negative')
            pack_into(buf, off, fd, file_off, handle, buf_off, length, 0)
            off += req_sz

        arr_ptr = cast(byref(c_char.from_buffer(buf)), _DEV_READ_REQ_PTR)
        self.lib.jfs_pread_device_batch(c_int64(_tid()), c_int64(self.h), arr_ptr, c_int32(n))
        return memoryview(buf)[:need].cast('q')[5::6].tolist()

    def iter_safetensors_device(self, path, device=None, slab_size=None, *, filter_fn=None, stats=None):
        """Stream ``(name, device_tensor)`` from JuiceFS safetensors via xDS P2P DMA."""
        from .safetensors import iter_safetensors_device
        return iter_safetensors_device(self, path, device=device, slab_size=slab_size, filter_fn=filter_fn, stats=stats)

    def load_safetensors_device(self, path, device=None, slab_size=None, *, filter_fn=None, stats=None):
        """Load JuiceFS safetensors file(s) into a dict of owning accelerator tensors via xDS."""
        from .safetensors import load_safetensors_device
        return load_safetensors_device(self, path, device=device, slab_size=slab_size, filter_fn=filter_fn, stats=stats)


class _File(object):
    """A JuiceFS file."""
    def __init__(self, lib, fd, path, mode, flag, length, client=None):
        self.lib = lib
        self._client = client
        self.fd = fd
        self.name = path
        self.flag = flag
        self.length = length
        self.closed = False
        self.append = 'a' in mode
        self.off = self.length if self.append else 0

    def __fspath__(self):
        return self.name

    def readable(self):
        return self.flag & MODE_READ != 0

    def writable(self):
        return self.flag & MODE_WRITE != 0

    def seekable(self):
        return True

    def fileno(self):
        return self.fd

    def isatty(self):
        return False

    def read(self, size=-1):
        """Read at most size bytes, returned as a byes."""
        self._check_closed()
        if self.flag & MODE_READ == 0:
            raise io.UnsupportedOperation('not readable')
        # read directly
        rs = []
        got = 0
        while size > 0 or size < 0:
            n = 4 << 20
            if size > 0 and size < n:
                n = size
            buf = bytes(n)
            n = self.lib.jfs_pread(c_int64(_tid()), c_int32(self.fd), buf, c_int32(n), c_int64(self.off+got))
            if n == 0:
                break
            if n < len(buf):
                buf = buf[:n]
            rs.append(buf)
            got += n
            if size > 0:
                size -= n
        if len(rs) == 1:
            buf = rs[0]
        else:
            buf = b''.join(rs)
        self.off += len(buf)
        return buf

    def readinto(self, buffer):
        """Read bytes into a writable, contiguous buffer."""
        self._check_closed()
        with memoryview(buffer) as view:
            if view.readonly:
                raise TypeError('readinto() argument must be a writable bytes-like object')
            with view.cast('B') as byte_view:
                data = self.read(len(byte_view))
                byte_view[:len(data)] = data
                return len(data)

    def write(self, data):
        """Write the string data to the file."""
        self._check_closed()
        if isinstance(data, memoryview):
            data = data.tobytes()
        if not isinstance(data, six.binary_type):
            raise TypeError(f"a bytes-like object is required, not '{type(data).__name__}'")
        if not self.writable():
            raise io.UnsupportedOperation('not writable')

        if not data:
            return 0
        if self.append:
            self.off = self.length
        n = self.lib.jfs_pwrite(c_int64(_tid()), c_int32(self.fd), data, c_int32(len(data)), c_int64(self.off))
        self.off += n
        if self.off > self.length:
            self.length = self.off
        return n

    def seek(self, offset, whence=0):
        """Set the stream position to the given byte offset.
        offset is interpreted relative to the position indicated by whence.
        The default value for whence is SEEK_SET."""
        self._check_closed()
        if whence not in (os.SEEK_SET, os.SEEK_CUR, os.SEEK_END):
            raise ValueError(f'invalid whence ({whence}, should be {os.SEEK_SET}, {os.SEEK_CUR} or {os.SEEK_END})')
        if whence == os.SEEK_SET:
            self.off = offset
        elif whence == os.SEEK_CUR:
            self.off += offset
        else:
            self.off = self.length + offset
        return self.off

    def tell(self):
        """Return the current stream position."""
        self._check_closed()
        return self.off

    def truncate(self, size=None):
        """Truncate the file to at most size bytes.
        Size defaults to the current file position, as returned by tell()."""
        self._check_closed()
        if not self.writable():
            raise io.UnsupportedOperation('File not open for writing')
        if size is None:
            size = self.tell()
        self.lib.jfs_ftruncate(c_int64(_tid()), c_int32(self.fd), c_uint64(size))
        self.length = size
        return size

    def flush(self):
        return

    def fsync(self):
        self.lib.jfs_fsync(c_int64(_tid()), c_int32(self.fd))

    def close(self):
        if self.closed:
            return
        self.lib.jfs_close(c_int64(_tid()), c_int32(self.fd))
        self.closed = True

    def __del__(self):
        self.close()

    def _check_closed(self):
        if self.closed:
            raise ValueError('I/O operation on closed file.')

    def readline(self): # TODO: add parameter `size=-1`
        """Read until newline or EOF."""
        ls = self.readlines(1)
        if ls:
            return ls[0]
        return b''

    def xreadlines(self):
        return self

    def readlines(self, hint=-1):
        """Return lines; a positive hint counts lines, not bytes."""
        self._check_closed()
        if hint is None or hint <= 0:
            data = self.read(-1)
        else:
            # Unlike the standard library's size hint, this is a line limit.
            rs = []
            while hint > 0:
                r = self.read(1)
                if not r:
                    break
                rs.append(r)
                if r == b'\n':
                    hint -= 1
            data = b''.join(rs)
        return io.BytesIO(data).readlines()

    def writelines(self, lines):
        """Write a list of lines to the file."""
        self._check_closed()
        self.write(b''.join(lines))
        self.flush()

    def pread_device(self, dev_buf, length=None, file_offset=0, buf_offset=0):
        """Read directly from file_offset into a registered DeviceBuffer via xDS P2P DMA.

        Callers must ensure no conflicting device kernels access the target range while reading.
        """
        _check_not_forked(getattr(self._client, '_pid', None))
        self._check_closed()
        if not self.readable():
            raise io.UnsupportedOperation('not readable')
        if isinstance(dev_buf, DeviceBuffer):
            if dev_buf.closed:
                raise ValueError('device buffer is closed')
            if self._client is not None and dev_buf._client is not self._client:
                raise ValueError('device buffer belongs to a different Client')
            handle = dev_buf.handle
            if length is None:
                length = dev_buf.size - int(buf_offset)
        else:
            handle = int(dev_buf)
            if length is None:
                raise ValueError('length is required when passing a raw buffer handle')
        if length < 0 or buf_offset < 0 or file_offset < 0:
            raise ValueError('length, buf_offset, and file_offset must be non-negative')
        return self.lib.jfs_pread_device(
            c_int64(_tid()), c_int32(self.fd), c_uint64(handle),
            c_uint64(buf_offset), c_uint64(length), c_int64(file_offset)
        )

    def read_device(self, dev_buf, length=None, buf_offset=0):
        """Read directly from the current file offset into a registered DeviceBuffer."""
        n = self.pread_device(dev_buf, length=length, file_offset=self.off, buf_offset=buf_offset)
        self.off += n
        return n

    def pread_device_aligned_window(self, dev_buf, length, file_offset=0, buf_offset=0, alignment=4096):
        """Read an unaligned [file_offset, file_offset+length) span via an aligned P2P DMA window.

        Rounds file_offset down and end up to `alignment` (power of 2, default 4096) so transfers
        stay on the zero-copy NVMe->VRAM P2P fast path (e.g. non-4KiB safetensors headers).
        Callers slice or shift their tensor starting at `buf_offset + leading_pad` on-device.

        Returns (valid_bytes, leading_pad, window_bytes).
        """
        align = int(alignment)
        if align <= 0 or (align & (align - 1)) != 0:
            raise ValueError('alignment must be a positive power of 2')
        file_off = int(file_offset)
        buf_off = int(buf_offset)
        req_len = int(length)
        if file_off < 0 or buf_off < 0 or req_len < 0:
            raise ValueError('length, buf_offset, and file_offset must be non-negative')
        if buf_off % align != 0:
            raise ValueError('buf_offset must be aligned to alignment')
        if req_len == 0:
            return 0, 0, 0
        aligned_off = file_off & ~(align - 1)
        leading_pad = file_off - aligned_off
        aligned_end = (file_off + req_len + align - 1) & ~(align - 1)
        window_len = aligned_end - aligned_off
        if isinstance(dev_buf, DeviceBuffer) and buf_off + window_len > dev_buf.size:
            raise ValueError('device buffer too small for aligned window')
        n = self.pread_device(dev_buf, length=window_len, file_offset=aligned_off, buf_offset=buf_off)
        valid = n - leading_pad
        if valid < 0:
            valid = 0
        elif valid > req_len:
            valid = req_len
        return valid, leading_pad, n

    def read_to_tensor(self, tensor, file_offset=0, length=None, buf_offset=0):
        """Read directly into a tensor-like device memory object via xDS.

        If the tensor's memory range already lies within an open registered DeviceBuffer on this
        Client (e.g. a pre-registered arena/slab), that registration is reused with zero control-plane
        overhead; otherwise the tensor is registered for the duration of the read and unregistered.
        """
        if self._client is None:
            raise RuntimeError('file is not associated with a Client')
        ptr, nbytes = _extract_device_memory(tensor)
        if buf_offset < 0 or buf_offset > nbytes:
            raise ValueError('buf_offset out of range for device buffer')
        req_len = (nbytes - buf_offset) if length is None else length
        if req_len < 0 or buf_offset + req_len > nbytes:
            raise ValueError('length out of range for device buffer')
        hit = self._client._find_registered_device_buffer(ptr, nbytes)
        if hit is not None:
            dev_buf, base_off = hit
            return self.pread_device(dev_buf, length=req_len, file_offset=file_offset, buf_offset=base_off + buf_offset)
        if req_len > 0 and getattr(self._client.lib, 'jfs_device_io_unit', None) is not None:
            try:
                io_unit = self._client.device_io_unit()
            except OSError:
                io_unit = 0
            if io_unit > 0:
                env_end = ((buf_offset + req_len + io_unit - 1) // io_unit) * io_unit
                if env_end > nbytes:
                    raise ValueError(
                        f'tensor backing size ({nbytes} B) is smaller than required xDS I/O-unit '
                        f'envelope ({env_end} B for io_unit={io_unit}); allocate and register a '
                        f'padded arena of client.aligned_device_size(...) bytes and pass a view'
                    )
        with self._client.register_device_buffer(tensor) as dev_buf:
            return self.pread_device(dev_buf, length=req_len, file_offset=file_offset, buf_offset=buf_offset)

class File(object):
    """A JuiceFS file."""
    def __init__(self, lib, fd, path, mode, flag, length, buffering, encoding=None, errors=None, client=None):
        self._client = client
        self._file = _File(lib, fd, path, mode, flag, length, client=client)

        if buffering < 0:
            buffering = 128<<10

        if buffering == 0:
            self.raw_io = self._file
        elif self._file.readable():
            if self._file.writable():
                self.raw_io = io.BufferedRandom(self._file, buffer_size=buffering)
            else:
                self.raw_io = io.BufferedReader(self._file, buffer_size=buffering)
        else:
            self.raw_io = io.BufferedWriter(self._file, buffer_size=buffering)

        if encoding:
            self.io = io.TextIOWrapper(self.raw_io, encoding=encoding, errors=errors)
        else:
            self.io = self.raw_io

    def __getattr__(self, name):
        return getattr(self.io, name)

    def __fspath__(self):
        return self._file.name

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __iter__(self):
        return self

    def __next__(self):
        return self.next()

    def next(self):
        line = self.readline()
        if line:
            return line
        raise StopIteration

    def fileno(self):
        return self._file.fd

    def isatty(self):
        return False

    def fsync(self):
        """Force write file data to the backend storage."""
        self.io.flush()
        return self._file.fsync()

    def close(self):
        """Close the file. A closed file cannot be used for further I/O operations."""
        self.io.close()
        self._file.close()

    def pread_device(self, dev_buf, length=None, file_offset=0, buf_offset=0):
        """Read directly from file_offset into a registered DeviceBuffer via xDS P2P DMA."""
        if self._file.writable() and self.raw_io is not self._file:
            self.io.flush()
        return self._file.pread_device(dev_buf, length=length, file_offset=file_offset, buf_offset=buf_offset)

    def read_device(self, dev_buf, length=None, buf_offset=0):
        """Read directly from the current file offset into a registered DeviceBuffer."""
        if self.raw_io is self._file:
            return self._file.read_device(dev_buf, length=length, buf_offset=buf_offset)
        if self._file.writable():
            self.io.flush()
        pos = self.io.tell()
        n = self._file.pread_device(dev_buf, length=length, file_offset=pos, buf_offset=buf_offset)
        self.io.seek(pos + n)
        return n

    def pread_device_aligned_window(self, dev_buf, length, file_offset=0, buf_offset=0, alignment=4096):
        """Read an unaligned [file_offset, file_offset+length) span via an aligned P2P DMA window.

        Returns (valid_bytes, leading_pad, window_bytes); see _File.pread_device_aligned_window.
        """
        if self._file.writable() and self.raw_io is not self._file:
            self.io.flush()
        return self._file.pread_device_aligned_window(
            dev_buf, length=length, file_offset=file_offset, buf_offset=buf_offset, alignment=alignment
        )

    def read_to_tensor(self, tensor, file_offset=0, length=None, buf_offset=0):
        """Read directly into a tensor-like device memory object via xDS.

        Reuses an open registered DeviceBuffer covering tensor if present; otherwise registers
        tensor for the duration of the read and unregisters on return.
        """
        if self._file.writable() and self.raw_io is not self._file:
            self.io.flush()
        return self._file.read_to_tensor(tensor, file_offset=file_offset, length=length, buf_offset=buf_offset)


def test():
    volume = os.getenv("JFS_VOLUME", "test")
    meta = os.getenv("JFS_META", "redis://localhost")
    v = Client(volume, meta, access_log="/tmp/jfs.log")
    with v.open("/.config", "r") as f:
        print(f.read())
    with v.open("/.stats", "r") as f:
        print(f.read())
    print(v.status())
    st = v.stat("/")
    print(st)
    if v.exists("/d"):
        v.rmr("/d")
    v.makedirs("/d")
    if v.exists("/d/file"):
        v.remove("/d/file")
    with v.open("/d/file", "w") as f:
        f.write("hello")
    with v.open("/d/file", "a+") as f:
        f.write("world")
    with v.open("/d/file") as f:
        data = f.read()
        assert data == "helloworld"
    with v.open("/d/file", "w") as f:
        f.write("hello")
    with v.open("/d/file", 'rb', 5) as f:
        data = f.readlines()
        assert data == [b"hello"]
    with v.open("/d/file", 'rb', 0) as f:
        data = f.readlines()
        assert data == [b"hello"]
    print(list(v.open("/d/file")))
    assert list(v.open("/d/file")) == ['hello']
    with v.open("/d/lines", 'wb') as f:
        f.write(b"first\rpart\nsecond\nlast")
    with v.open("/d/lines", 'rb', 0) as f:
        assert f.readline() == b"first\rpart\n"
        assert f.tell() == len(b"first\rpart\n")
        assert f.readline() == b"second\n"
        assert f.readline() == b"last"
        assert f.readline() == b''
    with v.open("/d/lines", 'rb', 0) as f:
        assert list(f) == [b"first\rpart\n", b"second\n", b"last"]
    v.remove("/d/lines")
    try:
        v.open("/d/d/file", "w")
    except OSError as e:
        if e.errno != errno.ENOENT:
            raise e
    else:
        raise AssertionError
    v.chmod("/d/file", 0o777)
    # v.chown("/d/file", 0, 0)
    v.symlink("/d/file", "/d/link")
    assert v.readlink("/d/link") == "file"
    v.unlink("/d/link")
    v.link("/d/file", "/d/link")
    v.rename("/d/link", "/d/link2")
    names = sorted(v.listdir("/d"))
    assert names == ["file", "link2"]
    v.setxattr("/d/file", "user.key", b"value\0")
    xx = v.getxattr("/d/file", "user.key")
    assert xx == b"value\0"
    print(v.listxattr("/d/file"))
    assert v.listxattr("/d/file") == ["user.key"]
    v.removexattr("/d/file", "user.key")
    assert v.listxattr("/d/file") == []
    with v.open("/d/file", "a") as f:
        f.seek(0, 0)
        f.write("world")
        assert f.truncate(2) == 2
        assert f.seek(0, 2) == 2
    assert v.open("/d/file").read() == "he"
    k=1024
    start = time.time()
    size = 0
    with v.open("/bigfile", mode="wb") as f:
        for i in range(4000):
            f.write(b"!"*(k*k))
            size += k*k
    print("write time:", time.time()-start, size>>20)
    start = time.time()
    size = 0
    with v.open("/bigfile",mode='rb') as f:
        while True:
            t = f.read(4*k)
            if not t: break
            size += len(t)
    print("read time:", time.time()-start, size>>20)
    v.remove("/bigfile")
    v.rmr("/d")


if __name__ == '__main__':
    test()
