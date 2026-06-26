"""zct_shm - userspace bridge to the Zero-Cost Kernel-Space Adapter buffer.

This module gives Python a single shared memory buffer that is, ideally, the
zero-copy mmap of the kernel module's buffer (/dev/zct_adapter). When the module
is not loaded (e.g. inside a container with no kernel headers), it transparently
falls back to an anonymous mmap hinted with MADV_HUGEPAGE so the *same code* runs
everywhere -- this is the "Both" path from the project plan.

Typical use during LoRA tuning:

    from zct_shm import ZctBuffer
    with ZctBuffer(nbytes=4 << 20) as buf:
        arr = buf.as_numpy("<i4")        # int32 view onto the shared pages
        arr[:weights.size] = q16(weights)  # stage adapter deltas, no copy out
        buf.apply_scale(0, weights.size, 1.5)  # kernel-side adjust (if loaded)

The fixed-point ABI (Q16.16) mirrors kernel/zct_adapter.h exactly.
"""

from __future__ import annotations

import ctypes
import fcntl
import mmap
import os
import struct

# --- ABI constants mirrored from kernel/zct_adapter.h ------------------------
ZCT_DEVICE_PATH = "/dev/zct_adapter"

ZCT_DTYPE_S32 = 0
ZCT_DTYPE_U8 = 1

Q16_ONE = 1 << 16


def to_q16(x: float) -> int:
    """Convert a float to a Q16.16 fixed-point int (matches kernel ABI)."""
    return int(round(x * Q16_ONE))


def from_q16(x: int) -> float:
    return x / Q16_ONE


# _IOC encoding (asm-generic), enough to recompute the ioctl numbers in pure
# Python so we never depend on a C header at runtime.
_IOC_NRBITS, _IOC_TYPEBITS, _IOC_SIZEBITS = 8, 8, 14
_IOC_NRSHIFT = 0
_IOC_TYPESHIFT = _IOC_NRSHIFT + _IOC_NRBITS
_IOC_SIZESHIFT = _IOC_TYPESHIFT + _IOC_TYPEBITS
_IOC_DIRSHIFT = _IOC_SIZESHIFT + _IOC_SIZEBITS
_IOC_NONE, _IOC_WRITE, _IOC_READ = 0, 1, 2


def _IOC(direction: int, typ: str, nr: int, size: int) -> int:
    return (
        (direction << _IOC_DIRSHIFT)
        | (ord(typ) << _IOC_TYPESHIFT)
        | (nr << _IOC_NRSHIFT)
        | (size << _IOC_SIZESHIFT)
    )


# struct zct_info { __u64 buf_size; __u64 page_size; __u64 apply_count; }
_INFO_FMT = "<QQQ"
_INFO_SIZE = struct.calcsize(_INFO_FMT)
# struct zct_scale_req { __u64 offset; __u64 count; __u32 dtype; __s32 scale_q16; }
_SCALE_FMT = "<QQIi"
_SCALE_SIZE = struct.calcsize(_SCALE_FMT)

ZCT_IOC_GET_INFO = _IOC(_IOC_READ, "Z", 1, _INFO_SIZE)
ZCT_IOC_APPLY_SCALE = _IOC(_IOC_WRITE, "Z", 2, _SCALE_SIZE)
ZCT_IOC_ZERO = _IOC(_IOC_NONE, "Z", 3, 0)

# MADV_HUGEPAGE is not exposed by the stdlib mmap module on all versions.
MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14)

_libc = ctypes.CDLL("libc.so.6", use_errno=True)


class ZctBuffer:
    """A shared buffer backed by the kernel device or an anonymous mmap."""

    def __init__(self, nbytes: int = 2 << 20, device_path: str = ZCT_DEVICE_PATH):
        self.requested = nbytes
        self.device_path = device_path
        self.backend = "fallback"
        self._fd = -1
        self.mm: mmap.mmap | None = None
        self.size = 0
        self._open()

    # -- lifecycle -----------------------------------------------------------
    def _open(self) -> None:
        if os.path.exists(self.device_path):
            try:
                self._open_device()
                return
            except OSError as exc:  # pragma: no cover - host dependent
                print(f"[zct_shm] device open failed ({exc}); using fallback")
        self._open_fallback()

    def _open_device(self) -> None:
        self._fd = os.open(self.device_path, os.O_RDWR)
        info = self._get_info()
        self.size = info["buf_size"]
        self.mm = mmap.mmap(self._fd, self.size, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        self.backend = "kernel"
        print(
            f"[zct_shm] zero-copy mmap of {self.device_path}: "
            f"{self.size} bytes, page_size={info['page_size']}"
        )

    def _open_fallback(self) -> None:
        # Round up to 2 MiB so MADV_HUGEPAGE has a chance to back it with a THP.
        huge = 2 << 20
        self.size = ((self.requested + huge - 1) // huge) * huge
        self.mm = mmap.mmap(-1, self.size)  # anonymous, private
        # Take the address without leaving an exported buffer pointer behind
        # (otherwise mmap.close() later raises BufferError).
        cbuf = (ctypes.c_char * self.size).from_buffer(self.mm)
        addr = ctypes.addressof(cbuf)
        rc = _libc.madvise(ctypes.c_void_p(addr), ctypes.c_size_t(self.size),
                           ctypes.c_int(MADV_HUGEPAGE))
        del cbuf  # release the export
        if rc != 0:
            err = ctypes.get_errno()
            print(f"[zct_shm] madvise(MADV_HUGEPAGE) not applied (errno={err})")
        self.backend = "fallback"
        print(
            f"[zct_shm] anonymous mmap fallback (no kernel module): "
            f"{self.size} bytes, MADV_HUGEPAGE requested"
        )

    def close(self) -> None:
        if self.mm is not None:
            try:
                self.mm.close()
            except BufferError:
                # A numpy/ctypes view onto the buffer is still alive. Drop it
                # via GC and retry; if it persists, the OS reclaims the mapping
                # at process exit anyway.
                import gc

                gc.collect()
                try:
                    self.mm.close()
                except BufferError:
                    print("[zct_shm] note: buffer view still referenced; "
                          "mapping will be freed at process exit")
            self.mm = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "ZctBuffer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- data access ---------------------------------------------------------
    def as_numpy(self, dtype="<i4"):
        """Return a numpy view onto the shared buffer (no copy)."""
        import numpy as np

        return np.frombuffer(self.mm, dtype=dtype)

    def _get_info(self) -> dict:
        buf = bytearray(_INFO_SIZE)
        fcntl.ioctl(self._fd, ZCT_IOC_GET_INFO, buf, True)
        bsz, psz, cnt = struct.unpack(_INFO_FMT, bytes(buf))
        return {"buf_size": bsz, "page_size": psz, "apply_count": cnt}

    def info(self) -> dict:
        if self.backend == "kernel":
            return self._get_info()
        return {"buf_size": self.size, "page_size": mmap.PAGESIZE, "apply_count": 0}

    # -- the kernel-side tensor adjustment -----------------------------------
    def apply_scale(self, offset: int, count: int, scale: float,
                    dtype: int = ZCT_DTYPE_S32) -> bool:
        """Scale [offset, offset+count) by `scale` in Q16.16.

        Runs in the kernel when the module is loaded (true zero-copy adjust),
        otherwise performs the identical math in NumPy so behaviour matches.
        Returns True if the kernel performed the op.
        """
        scale_q16 = to_q16(scale)
        if self.backend == "kernel":
            req = struct.pack(_SCALE_FMT, offset, count, dtype, scale_q16)
            fcntl.ioctl(self._fd, ZCT_IOC_APPLY_SCALE, req)
            return True
        # Userspace-equivalent fallback (mirrors the kernel's integer math).
        arr = self.as_numpy("<i4" if dtype == ZCT_DTYPE_S32 else "u1")
        seg = arr[offset:offset + count].astype("int64")
        seg = (seg * scale_q16) >> 16
        if dtype == ZCT_DTYPE_U8:
            seg = seg.clip(0, 255)
        arr[offset:offset + count] = seg.astype(arr.dtype)
        return False


def _self_test() -> None:
    import numpy as np

    print("=== zct_shm self-test ===")
    with ZctBuffer(nbytes=1 << 20) as buf:
        print("backend:", buf.backend, "| info:", buf.info())
        arr = buf.as_numpy("<i4")
        vals = np.arange(8, dtype="int32") * to_q16(1.0)  # 0,1,2,... in Q16.16
        arr[:8] = vals
        did_kernel = buf.apply_scale(0, 8, 2.0)
        out = [from_q16(int(x)) for x in arr[:8]]
        print("after x2 (kernel=%s):" % did_kernel, out)
        assert out == [0, 2, 4, 6, 8, 10, 12, 14], out
        del arr  # drop the view before the buffer is closed
    print("OK")


if __name__ == "__main__":
    _self_test()
