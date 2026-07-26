"""zct_shm - userspace bridge to the Zero-Cost Kernel-Space Adapter buffer.

Gives Python one shared, slotted memory region plus a set of fixed-point tensor
operations that run as close to the metal as the machine allows:

    backend "kernel"    /dev/zct_adapter is mmap'd; ops run *inside the kernel*
                        on the shared pages via ZCT_IOC_EXEC. True zero copy
                        across the syscall boundary.
    backend "fallback"  anonymous mmap + MADV_HUGEPAGE; ops run through
                        libzct_ops.so, which is ../kernel/zct_ops.h compiled for
                        userspace -- the *same C code* the module runs, so
                        results are bit-identical (see test_parity.py).
    backend "numpy"     last resort if the .so was never built. Emulates the
                        fixed-point semantics; may differ in rounding corner
                        cases, and says so.

The buffer is divided into slots, so a whole workflow lives in one mapping:

    with ZctBuffer(slot_mib=4, n_slots=4) as buf:
        W, G, M = buf.slot(0), buf.slot(1), buf.slot(2)
        G[:n] = grad_q16                 # stage gradients, no copy
        buf.axpy(dst=1, src=1, count=n, alpha=1.0)   # accumulate in kernel
        buf.sgd(w=0, grad=1, mom=2, count=n, lr=0.01, mu=0.9)

Slot indices, not arrays, are passed to the ops: the data never moves.
"""

from __future__ import annotations

import ctypes
import fcntl
import mmap
import os
import struct

# --- ABI constants mirrored from kernel/zct_adapter.h ------------------------
ZCT_DEVICE_PATH = "/dev/zct_adapter"
ZCT_PROC_PATH = "/proc/zct_adapter"

ZCT_DTYPE_S32 = 0
ZCT_DTYPE_U8 = 1

# enum zct_op
OP_SCALE, OP_AXPY, OP_SGD, OP_BLEND, OP_QUANTIZE_I8, OP_DEQUANT_I8, OP_L1_NORM = range(7)
OP_MAX = 7
OP_NAMES = ["scale", "axpy", "sgd", "blend", "quantize_i8", "dequant_i8", "l1_norm"]

Q16_ONE = 1 << 16
Q16_SHIFT = 16


def to_q16(x: float) -> int:
    """Convert a float to Q16.16 fixed point (matches the kernel ABI)."""
    return int(round(x * Q16_ONE))


def from_q16(x: int) -> float:
    return x / Q16_ONE


# --- _IOC encoding (asm-generic), recomputed in pure Python -------------------
_IOC_NRBITS, _IOC_TYPEBITS, _IOC_SIZEBITS = 8, 8, 14
_IOC_NRSHIFT = 0
_IOC_TYPESHIFT = _IOC_NRSHIFT + _IOC_NRBITS
_IOC_SIZESHIFT = _IOC_TYPESHIFT + _IOC_TYPEBITS
_IOC_DIRSHIFT = _IOC_SIZESHIFT + _IOC_SIZEBITS
_IOC_NONE, _IOC_WRITE, _IOC_READ = 0, 1, 2


def _IOC(direction: int, typ: str, nr: int, size: int) -> int:
    return ((direction << _IOC_DIRSHIFT) | (ord(typ) << _IOC_TYPESHIFT)
            | (nr << _IOC_NRSHIFT) | (size << _IOC_SIZESHIFT))


_INFO_FMT = "<QQQ"                       # struct zct_info
_SCALE_FMT = "<QQIi"                     # struct zct_scale_req
_OP_FMT = "<IIIIQQiiq"                   # struct zct_op_req
_LAYOUT_FMT = "<QQQQQII"                 # struct zct_layout
_STATS_FMT = "<" + "Q" * (3 + OP_MAX + 1)  # struct zct_stats

ZCT_IOC_GET_INFO = _IOC(_IOC_READ, "Z", 1, struct.calcsize(_INFO_FMT))
ZCT_IOC_APPLY_SCALE = _IOC(_IOC_WRITE, "Z", 2, struct.calcsize(_SCALE_FMT))
ZCT_IOC_ZERO = _IOC(_IOC_NONE, "Z", 3, 0)
ZCT_IOC_EXEC = _IOC(_IOC_READ | _IOC_WRITE, "Z", 4, struct.calcsize(_OP_FMT))
ZCT_IOC_GET_LAYOUT = _IOC(_IOC_READ, "Z", 5, struct.calcsize(_LAYOUT_FMT))
ZCT_IOC_SET_ACTIVE = _IOC(_IOC_WRITE, "Z", 6, 4)
ZCT_IOC_GET_STATS = _IOC(_IOC_READ, "Z", 7, struct.calcsize(_STATS_FMT))

MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14)
_libc = ctypes.CDLL("libc.so.6", use_errno=True)

_HERE = os.path.dirname(os.path.abspath(__file__))
_SO_PATH = os.path.join(_HERE, "libzct_ops.so")


def _load_ops_lib():
    """dlopen libzct_ops.so (the kernel's own numerics, compiled for userspace)."""
    if not os.path.exists(_SO_PATH):
        return None
    try:
        lib = ctypes.CDLL(_SO_PATH)
    except OSError:
        return None
    c_s32p, c_s8p = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8)
    c_u64, c_s32 = ctypes.c_uint64, ctypes.c_int32
    lib.zct_scale.argtypes = [c_s32p, c_u64, c_s32]
    lib.zct_scale.restype = None
    lib.zct_axpy.argtypes = [c_s32p, c_s32p, c_u64, c_s32]
    lib.zct_axpy.restype = None
    lib.zct_sgd.argtypes = [c_s32p, c_s32p, c_s32p, c_u64, c_s32, c_s32]
    lib.zct_sgd.restype = None
    lib.zct_blend.argtypes = [c_s32p, c_s32p, c_s32p, c_u64, c_s32, c_s32]
    lib.zct_blend.restype = None
    lib.zct_quantize_i8.argtypes = [c_s32p, c_s8p, c_u64, c_s32]
    lib.zct_quantize_i8.restype = None
    lib.zct_dequantize_i8.argtypes = [c_s8p, c_s32p, c_u64, c_s32]
    lib.zct_dequantize_i8.restype = None
    lib.zct_l1_norm.argtypes = [c_s32p, c_u64]
    lib.zct_l1_norm.restype = c_s32
    lib.zct_qmul_export.argtypes = [c_s32, c_s32]
    lib.zct_qmul_export.restype = c_s32
    return lib


_OPS = _load_ops_lib()


def ops_available() -> bool:
    return _OPS is not None


# --- pure-Python reference semantics (used only if the .so is missing) -------
def _py_qmul(a: int, b: int) -> int:
    v = a * b
    half = 1 << (Q16_SHIFT - 1)
    r = (v + half) >> Q16_SHIFT if v >= 0 else -(((-v) + half) >> Q16_SHIFT)
    return max(-(1 << 31), min((1 << 31) - 1, r))


class ZctBuffer:
    """A slotted shared buffer with in-kernel (or bit-identical) tensor ops."""

    def __init__(self, slot_mib: int = 2, n_slots: int = 4,
                 device_path: str = ZCT_DEVICE_PATH, nbytes: int | None = None):
        # `nbytes` is accepted for backwards compatibility with v0.1 callers.
        if nbytes is not None:
            slot_mib = max(1, (nbytes + (1 << 20) - 1) >> 20)
            n_slots = 1
        self.req_slot_bytes = slot_mib << 20
        self.req_slots = n_slots
        self.device_path = device_path
        self.backend = "fallback"
        self._fd = -1
        self.mm: mmap.mmap | None = None
        self.size = 0
        self.n_slots = n_slots
        self.slot_bytes = 0
        self.slot_elems = 0
        self.active_slot = 0
        self._base = 0
        self._local_stats = {"ops_total": 0, "elems_total": 0,
                             "bytes_zero_copied": 0, "slot_switches": 0,
                             "op_count": [0] * OP_MAX}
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
        lay = self._ioctl_layout()
        self.size = lay["buf_size"]
        self.n_slots = lay["n_slots"]
        self.slot_bytes = lay["slot_bytes"]
        self.slot_elems = lay["slot_elems"]
        self.active_slot = lay["active_slot"]
        self.mm = mmap.mmap(self._fd, self.size, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        self._base = self._address_of(self.mm)
        self.backend = "kernel"
        print(f"[zct_shm] zero-copy mmap of {self.device_path}: {self.size} bytes, "
              f"{self.n_slots} slots x {self.slot_bytes} bytes; ops run in kernel")

    def _open_fallback(self) -> None:
        huge = 2 << 20
        self.slot_bytes = ((self.req_slot_bytes + huge - 1) // huge) * huge
        self.n_slots = self.req_slots
        self.size = self.slot_bytes * self.n_slots
        self.slot_elems = self.slot_bytes // 4
        self.mm = mmap.mmap(-1, self.size)
        self._base = self._address_of(self.mm)
        rc = _libc.madvise(ctypes.c_void_p(self._base), ctypes.c_size_t(self.size),
                           ctypes.c_int(MADV_HUGEPAGE))
        if rc != 0:
            print(f"[zct_shm] madvise(MADV_HUGEPAGE) not applied "
                  f"(errno={ctypes.get_errno()})")
        self.backend = "fallback"
        how = "libzct_ops.so (same C as kernel)" if _OPS else "numpy emulation"
        print(f"[zct_shm] anonymous mmap fallback: {self.size} bytes, "
              f"{self.n_slots} slots, MADV_HUGEPAGE requested; ops via {how}")

    @staticmethod
    def _address_of(mm: mmap.mmap) -> int:
        cbuf = (ctypes.c_char * len(mm)).from_buffer(mm)
        addr = ctypes.addressof(cbuf)
        del cbuf  # release the export so mm.close() stays legal
        return addr

    def close(self) -> None:
        if self.mm is not None:
            try:
                self.mm.close()
            except BufferError:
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
        """Numpy view over the entire mapping (no copy)."""
        import numpy as np
        return np.frombuffer(self.mm, dtype=dtype)

    def slot(self, index: int, dtype="<i4"):
        """Numpy view over one slot (no copy)."""
        import numpy as np
        if not 0 <= index < self.n_slots:
            raise IndexError(f"slot {index} out of range (n_slots={self.n_slots})")
        itemsize = np.dtype(dtype).itemsize
        start = index * self.slot_bytes
        return np.frombuffer(self.mm, dtype=dtype,
                             count=self.slot_bytes // itemsize,
                             offset=start)

    def _slot_ptr(self, index: int, offset_elems: int = 0, ctype=ctypes.c_int32):
        addr = self._base + index * self.slot_bytes + offset_elems * ctypes.sizeof(ctype)
        return ctypes.cast(addr, ctypes.POINTER(ctype))

    # -- ioctl plumbing ------------------------------------------------------
    def _ioctl_layout(self) -> dict:
        buf = bytearray(struct.calcsize(_LAYOUT_FMT))
        fcntl.ioctl(self._fd, ZCT_IOC_GET_LAYOUT, buf, True)
        bs, ns, sb, se, ps, act, _ = struct.unpack(_LAYOUT_FMT, bytes(buf))
        return {"buf_size": bs, "n_slots": ns, "slot_bytes": sb,
                "slot_elems": se, "page_size": ps, "active_slot": act}

    def layout(self) -> dict:
        if self.backend == "kernel":
            return self._ioctl_layout()
        return {"buf_size": self.size, "n_slots": self.n_slots,
                "slot_bytes": self.slot_bytes, "slot_elems": self.slot_elems,
                "page_size": mmap.PAGESIZE, "active_slot": self.active_slot}

    def info(self) -> dict:
        """Back-compat summary (v0.1 API)."""
        lay = self.layout()
        return {"buf_size": lay["buf_size"], "page_size": lay["page_size"],
                "apply_count": self.stats()["ops_total"]}

    def stats(self) -> dict:
        if self.backend == "kernel":
            buf = bytearray(struct.calcsize(_STATS_FMT))
            fcntl.ioctl(self._fd, ZCT_IOC_GET_STATS, buf, True)
            vals = struct.unpack(_STATS_FMT, bytes(buf))
            return {"ops_total": vals[0], "elems_total": vals[1],
                    "bytes_zero_copied": vals[2],
                    "op_count": list(vals[3:3 + OP_MAX]),
                    "slot_switches": vals[3 + OP_MAX]}
        return dict(self._local_stats, op_count=list(self._local_stats["op_count"]))

    def _tally(self, op: int, count: int, fanout: int) -> None:
        s = self._local_stats
        s["ops_total"] += 1
        s["op_count"][op] += 1
        s["elems_total"] += count
        s["bytes_zero_copied"] += count * fanout * 4

    def set_active(self, slot: int) -> None:
        """Hot-swap the active adapter slot (no reload, no copy)."""
        if not 0 <= slot < self.n_slots:
            raise IndexError(f"slot {slot} out of range")
        if self.backend == "kernel":
            fcntl.ioctl(self._fd, ZCT_IOC_SET_ACTIVE, struct.pack("<I", slot))
        else:
            self._local_stats["slot_switches"] += 1
        self.active_slot = slot

    def proc_stats(self) -> str:
        """Read /proc/zct_adapter (kernel backend only)."""
        if os.path.exists(ZCT_PROC_PATH):
            with open(ZCT_PROC_PATH) as f:
                return f.read()
        return "(kernel module not loaded; no /proc/zct_adapter)"

    # -- the operation dispatcher -------------------------------------------
    def _exec_kernel(self, op, dst, src, aux, offset, count, a0, a1) -> int:
        req = bytearray(struct.pack(_OP_FMT, op, dst, src, aux,
                                    offset, count, a0, a1, 0))
        fcntl.ioctl(self._fd, ZCT_IOC_EXEC, req, True)
        return struct.unpack(_OP_FMT, bytes(req))[8]

    def _check(self, count: int, offset: int, *slots: int) -> None:
        for s in slots:
            if not 0 <= s < self.n_slots:
                raise IndexError(f"slot {s} out of range (n_slots={self.n_slots})")
        if offset + count > self.slot_elems:
            raise ValueError(f"range {offset}+{count} exceeds slot "
                             f"({self.slot_elems} elems)")

    # -- public ops ----------------------------------------------------------
    def scale(self, dst: int, count: int, factor: float, offset: int = 0) -> None:
        """dst *= factor, in place on the shared pages."""
        self._check(count, offset, dst)
        if self.backend == "kernel":
            self._exec_kernel(OP_SCALE, dst, dst, dst, offset, count,
                              to_q16(factor), 0)
            return
        if _OPS:
            _OPS.zct_scale(self._slot_ptr(dst, offset), count, to_q16(factor))
        else:
            a = self.slot(dst)
            for i in range(offset, offset + count):
                a[i] = _py_qmul(int(a[i]), to_q16(factor))
        self._tally(OP_SCALE, count, 1)

    def axpy(self, dst: int, src: int, count: int, alpha: float,
             offset: int = 0) -> None:
        """dst += src * alpha -- fused gradient accumulation."""
        self._check(count, offset, dst, src)
        if self.backend == "kernel":
            self._exec_kernel(OP_AXPY, dst, src, dst, offset, count,
                              to_q16(alpha), 0)
            return
        if _OPS:
            _OPS.zct_axpy(self._slot_ptr(dst, offset), self._slot_ptr(src, offset),
                          count, to_q16(alpha))
        else:
            d, s = self.slot(dst), self.slot(src)
            for i in range(offset, offset + count):
                d[i] = max(-(1 << 31), min((1 << 31) - 1,
                                           int(d[i]) + _py_qmul(int(s[i]), to_q16(alpha))))
        self._tally(OP_AXPY, count, 2)

    def sgd(self, w: int, grad: int, mom: int, count: int, lr: float,
            mu: float = 0.0, offset: int = 0) -> None:
        """Fused SGD(+momentum) step across three resident slots."""
        self._check(count, offset, w, grad, mom)
        if self.backend == "kernel":
            self._exec_kernel(OP_SGD, w, grad, mom, offset, count,
                              to_q16(lr), to_q16(mu))
            return
        if _OPS:
            _OPS.zct_sgd(self._slot_ptr(w, offset), self._slot_ptr(grad, offset),
                         self._slot_ptr(mom, offset), count, to_q16(lr), to_q16(mu))
        else:
            W, G, M = self.slot(w), self.slot(grad), self.slot(mom)
            for i in range(offset, offset + count):
                m = _py_qmul(int(M[i]), to_q16(mu)) + int(G[i])
                M[i] = m
                W[i] = int(W[i]) - _py_qmul(m, to_q16(lr))
        self._tally(OP_SGD, count, 3)

    def blend(self, dst: int, a: int, b: int, count: int, wa: float, wb: float,
              offset: int = 0) -> None:
        """dst = a*wa + b*wb -- zero-copy composition of two resident adapters."""
        self._check(count, offset, dst, a, b)
        if self.backend == "kernel":
            self._exec_kernel(OP_BLEND, dst, a, b, offset, count,
                              to_q16(wa), to_q16(wb))
            return
        if _OPS:
            _OPS.zct_blend(self._slot_ptr(dst, offset), self._slot_ptr(a, offset),
                           self._slot_ptr(b, offset), count, to_q16(wa), to_q16(wb))
        else:
            D, A, B = self.slot(dst), self.slot(a), self.slot(b)
            for i in range(offset, offset + count):
                D[i] = _py_qmul(int(A[i]), to_q16(wa)) + _py_qmul(int(B[i]), to_q16(wb))
        self._tally(OP_BLEND, count, 3)

    def quantize_i8(self, dst: int, src: int, count: int, inv_scale: float,
                    offset: int = 0) -> None:
        """Symmetric int8 quantization of a resident slab."""
        self._check(count, offset, dst, src)
        if self.backend == "kernel":
            self._exec_kernel(OP_QUANTIZE_I8, dst, src, dst, offset, count,
                              to_q16(inv_scale), 0)
            return
        if _OPS:
            _OPS.zct_quantize_i8(self._slot_ptr(src, offset),
                                 self._slot_ptr(dst, offset, ctypes.c_int8),
                                 count, to_q16(inv_scale))
        else:
            raise RuntimeError("quantize_i8 requires libzct_ops.so (run make)")
        self._tally(OP_QUANTIZE_I8, count, 1)

    def dequantize_i8(self, dst: int, src: int, count: int, scale: float,
                      offset: int = 0) -> None:
        self._check(count, offset, dst, src)
        if self.backend == "kernel":
            self._exec_kernel(OP_DEQUANT_I8, dst, src, dst, offset, count,
                              to_q16(scale), 0)
            return
        if _OPS:
            _OPS.zct_dequantize_i8(self._slot_ptr(src, offset, ctypes.c_int8),
                                   self._slot_ptr(dst, offset), count, to_q16(scale))
        else:
            raise RuntimeError("dequantize_i8 requires libzct_ops.so (run make)")
        self._tally(OP_DEQUANT_I8, count, 1)

    def l1_norm(self, src: int, count: int, offset: int = 0) -> float:
        """Sum of |elements| without copying the slab out of the mapping."""
        self._check(count, offset, src)
        if self.backend == "kernel":
            return from_q16(self._exec_kernel(OP_L1_NORM, src, src, src,
                                              offset, count, 0, 0))
        if _OPS:
            v = _OPS.zct_l1_norm(self._slot_ptr(src, offset), count)
        else:
            a = self.slot(src)
            v = sum(abs(int(x)) for x in a[offset:offset + count])
        self._tally(OP_L1_NORM, count, 1)
        return from_q16(v)

    # -- v0.1 compatibility --------------------------------------------------
    def apply_scale(self, offset: int, count: int, scale: float,
                    dtype: int = ZCT_DTYPE_S32) -> bool:
        """Legacy flat-buffer scale. Returns True if the kernel performed it."""
        if self.backend == "kernel":
            req = struct.pack(_SCALE_FMT, offset, count, dtype, to_q16(scale))
            fcntl.ioctl(self._fd, ZCT_IOC_APPLY_SCALE, req)
            return True
        if dtype == ZCT_DTYPE_S32 and _OPS:
            _OPS.zct_scale(self._slot_ptr(0, offset), count, to_q16(scale))
            self._tally(OP_SCALE, count, 1)
            return False
        arr = self.as_numpy("<i4" if dtype == ZCT_DTYPE_S32 else "u1")
        seg = arr[offset:offset + count].astype("int64")
        seg = (seg * to_q16(scale)) >> 16
        if dtype == ZCT_DTYPE_U8:
            seg = seg.clip(0, 255)
        arr[offset:offset + count] = seg.astype(arr.dtype)
        return False


def _self_test() -> None:
    import numpy as np

    print("=== zct_shm self-test ===")
    with ZctBuffer(slot_mib=2, n_slots=4) as buf:
        print("backend:", buf.backend, "| ops lib:", ops_available())
        print("layout:", buf.layout())

        # scale
        W = buf.slot(0)
        W[:8] = (np.arange(8) * Q16_ONE).astype("int32")
        buf.scale(dst=0, count=8, factor=2.0)
        got = [from_q16(int(x)) for x in W[:8]]
        assert got == [0, 2, 4, 6, 8, 10, 12, 14], got
        print("scale  ok:", got)

        # axpy (gradient accumulation)
        G = buf.slot(1)
        G[:8] = (np.ones(8) * Q16_ONE).astype("int32")
        buf.axpy(dst=0, src=1, count=8, alpha=0.5)
        got = [from_q16(int(x)) for x in W[:8]]
        assert got == [0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5], got
        print("axpy   ok:", got)

        # fused SGD step: w -= lr*(mu*m + g)
        W[:4] = (np.array([1, 2, 3, 4]) * Q16_ONE).astype("int32")
        G[:4] = (np.ones(4) * Q16_ONE).astype("int32")
        buf.slot(2)[:4] = 0
        buf.sgd(w=0, grad=1, mom=2, count=4, lr=0.5, mu=0.0)
        got = [from_q16(int(x)) for x in W[:4]]
        assert got == [0.5, 1.5, 2.5, 3.5], got
        print("sgd    ok:", got)

        # blend two resident adapters
        buf.slot(0)[:4] = (np.array([2, 2, 2, 2]) * Q16_ONE).astype("int32")
        buf.slot(1)[:4] = (np.array([4, 4, 4, 4]) * Q16_ONE).astype("int32")
        buf.blend(dst=3, a=0, b=1, count=4, wa=0.25, wb=0.75)
        got = [from_q16(int(x)) for x in buf.slot(3)[:4]]
        assert got == [3.5, 3.5, 3.5, 3.5], got
        print("blend  ok:", got)

        # l1 norm reduction
        buf.slot(0)[:4] = (np.array([-1, 2, -3, 4]) * Q16_ONE).astype("int32")
        n = buf.l1_norm(src=0, count=4)
        assert n == 10.0, n
        print("l1norm ok:", n)

        # int8 quantize / dequantize round trip
        if ops_available() or buf.backend == "kernel":
            buf.slot(0)[:4] = (np.array([1, -2, 3, -4]) * Q16_ONE).astype("int32")
            buf.quantize_i8(dst=1, src=0, count=4, inv_scale=10.0)
            q = buf.slot(1, dtype="i1")[:4].tolist()
            assert q == [10, -20, 30, -40], q
            buf.dequantize_i8(dst=2, src=1, count=4, scale=0.1)
            deq = [round(from_q16(int(x)), 3) for x in buf.slot(2)[:4]]
            print("quant  ok:", q, "->", deq)

        # adapter hot-swap
        buf.set_active(2)
        assert buf.layout()["active_slot"] == 2
        print("swap   ok: active_slot =", buf.layout()["active_slot"])

        st = buf.stats()
        print(f"stats: ops={st['ops_total']} elems={st['elems_total']} "
              f"zero_copied={st['bytes_zero_copied']}B")
        del W, G
    print("OK")


if __name__ == "__main__":
    _self_test()
