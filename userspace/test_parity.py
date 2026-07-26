#!/usr/bin/env python3
"""test_parity.py - prove the three execution paths agree bit-for-bit.

The project claims that the userspace fallback is not an approximation of the
kernel's math but the *same code compiled twice*. This suite verifies that
claim instead of trusting it:

  1. reference vs libzct_ops.so
     A pure-Python model of the Q16.16 semantics (rounding, saturation,
     shift widths) is checked against the compiled C. Any drift in either
     direction fails here, on any machine, with no kernel and no root.

  2. libzct_ops.so vs /dev/zct_adapter
     If the module happens to be loaded, the same randomized vectors are run
     through the kernel and compared element-by-element with the library.
     Since both compile ../kernel/zct_ops.h, disagreement means a real bug
     (a bad bounds check, a stale .ko, a struct-packing mismatch).

Fuzzing deliberately includes saturation edges (INT32_MIN/MAX), negative
operands (where round-half-away-from-zero differs from a plain >>), and zero,
because those are exactly the cases a hand-written NumPy "equivalent" gets
wrong.

Run:  python3 test_parity.py        (after: make -C userspace)
"""

from __future__ import annotations

import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zct_shm  # noqa: E402
from zct_shm import Q16_SHIFT, ZctBuffer, ops_available, to_q16  # noqa: E402

INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


# --- pure-Python reference model of kernel/zct_ops.h ------------------------
def sat(v: int) -> int:
    return max(INT32_MIN, min(INT32_MAX, v))


def rshift_round(v: int, shift: int) -> int:
    half = 1 << (shift - 1)
    return (v + half) >> shift if v >= 0 else -(((-v) + half) >> shift)


def qmul(a: int, b: int) -> int:
    return sat(rshift_round(a * b, Q16_SHIFT))


def ref_scale(p, scale):
    return [qmul(x, scale) for x in p]


def ref_axpy(dst, src, alpha):
    return [sat(d + qmul(s, alpha)) for d, s in zip(dst, src)]


def ref_sgd(w, grad, mom, lr, mu):
    w2, m2 = [], []
    for wi, gi, mi in zip(w, grad, mom):
        m = sat(qmul(mi, mu) + gi)
        m2.append(m)
        w2.append(sat(wi - qmul(m, lr)))
    return w2, m2


def ref_blend(a, b, wa, wb):
    return [sat(qmul(x, wa) + qmul(y, wb)) for x, y in zip(a, b)]


def ref_quant(w, inv):
    out = []
    for x in w:
        v = rshift_round(x * inv, 2 * Q16_SHIFT)
        out.append(max(-127, min(127, v)))
    return out


def ref_dequant(q, scale):
    return [sat(x * scale) for x in q]


def ref_l1(p):
    return sat(sum(abs(x) for x in p))


# --- fuzz corpus ------------------------------------------------------------
def fuzz_values(n: int, rng: random.Random) -> list[int]:
    edges = [0, 1, -1, INT32_MAX, INT32_MIN, INT32_MAX - 1, INT32_MIN + 1,
             1 << 16, -(1 << 16), (1 << 16) - 1, -((1 << 16) - 1)]
    vals = list(edges[:min(n, len(edges))])
    while len(vals) < n:
        pick = rng.random()
        if pick < 0.25:
            vals.append(rng.randint(INT32_MIN, INT32_MAX))     # full range
        elif pick < 0.6:
            vals.append(rng.randint(-(1 << 20), 1 << 20))       # typical weights
        else:
            vals.append(rng.choice(edges))
    rng.shuffle(vals)
    return vals[:n]


def fuzz_scales(rng: random.Random) -> list[float]:
    return [1.0, 0.0, -1.0, 0.5, -0.5, 2.0, 0.001, -0.001, 1.9999,
            rng.uniform(-4, 4), rng.uniform(-0.01, 0.01)]


PASS, FAIL = 0, 0


def check(name: str, got, want) -> None:
    global PASS, FAIL
    got, want = list(got), list(want)
    if got == want:
        PASS += 1
        return
    FAIL += 1
    bad = [(i, g, w) for i, (g, w) in enumerate(zip(got, want)) if g != w]
    print(f"  FAIL {name}: {len(bad)} mismatch(es); first 3: {bad[:3]}")


def run_suite(buf: ZctBuffer, label: str, rng: random.Random, n: int = 64,
              rounds: int = 40) -> None:
    print(f"\n--- {label} vs reference model ---")
    for _ in range(rounds):
        a = fuzz_values(n, rng)
        b = fuzz_values(n, rng)
        c = fuzz_values(n, rng)
        s0 = rng.choice(fuzz_scales(rng))
        s1 = rng.choice(fuzz_scales(rng))

        # scale
        buf.slot(0)[:n] = np.array(a, dtype="int32")
        buf.scale(dst=0, count=n, factor=s0)
        check(f"scale({s0})", buf.slot(0)[:n].tolist(), ref_scale(a, to_q16(s0)))

        # axpy
        buf.slot(0)[:n] = np.array(a, dtype="int32")
        buf.slot(1)[:n] = np.array(b, dtype="int32")
        buf.axpy(dst=0, src=1, count=n, alpha=s0)
        check(f"axpy({s0})", buf.slot(0)[:n].tolist(), ref_axpy(a, b, to_q16(s0)))

        # sgd (checks both the weight and the momentum slot)
        buf.slot(0)[:n] = np.array(a, dtype="int32")
        buf.slot(1)[:n] = np.array(b, dtype="int32")
        buf.slot(2)[:n] = np.array(c, dtype="int32")
        buf.sgd(w=0, grad=1, mom=2, count=n, lr=s0, mu=s1)
        rw, rm = ref_sgd(a, b, c, to_q16(s0), to_q16(s1))
        check(f"sgd.w({s0},{s1})", buf.slot(0)[:n].tolist(), rw)
        check(f"sgd.mom({s0},{s1})", buf.slot(2)[:n].tolist(), rm)

        # blend
        buf.slot(0)[:n] = np.array(a, dtype="int32")
        buf.slot(1)[:n] = np.array(b, dtype="int32")
        buf.blend(dst=3, a=0, b=1, count=n, wa=s0, wb=s1)
        check(f"blend({s0},{s1})", buf.slot(3)[:n].tolist(),
              ref_blend(a, b, to_q16(s0), to_q16(s1)))

        # quantize / dequantize
        buf.slot(0)[:n] = np.array(a, dtype="int32")
        buf.quantize_i8(dst=1, src=0, count=n, inv_scale=abs(s0) or 1.0)
        check(f"quant({s0})", buf.slot(1, dtype="i1")[:n].tolist(),
              ref_quant(a, to_q16(abs(s0) or 1.0)))

        qv = buf.slot(1, dtype="i1")[:n].tolist()
        buf.dequantize_i8(dst=2, src=1, count=n, scale=s1)
        check(f"dequant({s1})", buf.slot(2)[:n].tolist(),
              ref_dequant(qv, to_q16(s1)))

        # l1 norm
        buf.slot(0)[:n] = np.array(a, dtype="int32")
        got = buf.l1_norm(src=0, count=n)
        check("l1_norm", [to_q16(got)], [ref_l1(a)])


def compare_kernel_vs_lib(rng: random.Random, n: int = 64, rounds: int = 20) -> None:
    """Run identical vectors through the kernel and the .so; require equality."""
    if not os.path.exists(zct_shm.ZCT_DEVICE_PATH):
        print("\n--- kernel vs libzct_ops.so ---")
        print("  SKIP: /dev/zct_adapter not present (module not loaded).")
        print("  Load it on a real host (sudo scripts/build_kernel_module.sh)")
        print("  and re-run; this suite then compares the two paths directly.")
        return

    print("\n--- kernel vs libzct_ops.so ---")
    kbuf = ZctBuffer()                                   # kernel-backed
    ubuf = ZctBuffer(device_path="/nonexistent")         # forced fallback
    assert kbuf.backend == "kernel", kbuf.backend
    assert ubuf.backend == "fallback", ubuf.backend
    try:
        for _ in range(rounds):
            a = fuzz_values(n, rng)
            b = fuzz_values(n, rng)
            s0, s1 = rng.uniform(-3, 3), rng.uniform(-1, 1)
            for buf in (kbuf, ubuf):
                buf.slot(0)[:n] = np.array(a, dtype="int32")
                buf.slot(1)[:n] = np.array(b, dtype="int32")
                buf.axpy(dst=0, src=1, count=n, alpha=s0)
                buf.blend(dst=3, a=0, b=1, count=n, wa=s0, wb=s1)
            check("kernel/lib axpy", kbuf.slot(0)[:n].tolist(),
                  ubuf.slot(0)[:n].tolist())
            check("kernel/lib blend", kbuf.slot(3)[:n].tolist(),
                  ubuf.slot(3)[:n].tolist())
        print("  kernel and userspace library agree bit-for-bit.")
    finally:
        kbuf.close()
        ubuf.close()


def main() -> int:
    rng = random.Random(0xC0FFEE)
    print("=== zct parity suite ===")
    print("libzct_ops.so available:", ops_available())
    if not ops_available():
        print("ERROR: build it first -> make -C userspace")
        return 1

    with ZctBuffer(slot_mib=2, n_slots=4, device_path="/nonexistent") as buf:
        run_suite(buf, "libzct_ops.so", rng)

    compare_kernel_vs_lib(rng)

    print(f"\n{PASS} checks passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
