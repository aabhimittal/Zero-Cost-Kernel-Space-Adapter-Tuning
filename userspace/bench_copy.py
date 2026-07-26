"""bench_copy.py - micro-benchmark illustrating the zero-copy idea.

It compares two ways of applying a scalar adjustment to a large tensor staged in
the shared buffer:

  1. "copy path"  : read the region into a fresh NumPy array, scale it, write it
                    back -- i.e. an extra round-trip allocation/copy each step.
  2. "zero-copy"  : scale in place on the mmap'd buffer via ZctBuffer.apply_scale
                    (kernel ioctl when the module is loaded, in-place NumPy
                    otherwise). No extra staging buffer is allocated.

This is a didactic stand-in for why routing gradient/adapter adjustments through
a shared, in-place buffer avoids CPU<->RAM copy churn during memory-bound CPU
training. Numbers vary by machine; the point is the structural difference.
"""

from __future__ import annotations

import time

import numpy as np

from zct_shm import ZctBuffer, to_q16


def bench(n_elems: int = 1_000_000, iters: int = 50) -> None:
    nbytes = n_elems * 4
    with ZctBuffer(nbytes=nbytes) as buf:
        arr = buf.as_numpy("<i4")
        arr[:n_elems] = (np.arange(n_elems) % 1000).astype("int32") * to_q16(1.0)
        base = arr[:n_elems].copy()

        # 1) copy path: allocate + scale + write back each iteration.
        arr[:n_elems] = base
        t0 = time.perf_counter()
        for _ in range(iters):
            tmp = arr[:n_elems].astype("int64")        # copy out
            tmp = (tmp * to_q16(1.0001)) >> 16          # scale
            arr[:n_elems] = tmp.astype("int32")         # copy back
        t_copy = time.perf_counter() - t0

        # 2) zero-copy path: in-place adjust on the shared buffer.
        arr[:n_elems] = base
        t0 = time.perf_counter()
        for _ in range(iters):
            buf.apply_scale(0, n_elems, 1.0001)
        t_zc = time.perf_counter() - t0

        print(f"backend          : {buf.backend}")
        print(f"elements         : {n_elems:,}  iters: {iters}")
        print(f"copy path        : {t_copy*1e3:8.2f} ms")
        print(f"zero-copy path   : {t_zc*1e3:8.2f} ms")
        if t_zc > 0:
            print(f"speedup          : {t_copy / t_zc:6.2f}x")
        if buf.backend == "fallback":
            print("note: the in-place path ran through libzct_ops.so -- the same C\n"
                  "      the kernel module compiles. Loading the module additionally\n"
                  "      removes the syscall-boundary copy for staged tensors.")
        else:
            print("note: the in-place path executed inside the kernel on the mapped\n"
                  "      pages; no tensor data crossed the syscall boundary.")


if __name__ == "__main__":
    bench()
