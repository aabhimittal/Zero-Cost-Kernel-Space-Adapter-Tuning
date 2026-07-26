// SPDX-License-Identifier: GPL-2.0
/*
 * libzct_ops.c - userspace shared library exporting the kernel's tensor kernels.
 *
 * This file compiles ../kernel/zct_ops.h *without* __KERNEL__ defined, producing
 * libzct_ops.so. Python (userspace/zct_shm.py) dlopen's it via ctypes and calls
 * these entry points whenever /dev/zct_adapter is unavailable.
 *
 * The consequence is the interesting part: the fallback path is not a NumPy
 * approximation of what the kernel does -- it is the same C source, the same
 * Q16.16 rounding, the same saturation behaviour, compiled for userspace. Any
 * change to the numerics automatically applies to both sides, and
 * test_parity.py asserts the two agree bit-for-bit.
 *
 * Build:  make -C userspace          (or: cc -shared -fPIC -O2 -I../kernel ...)
 */

#include "zct_ops.h"

#define ZCT_EXPORT __attribute__((visibility("default")))

ZCT_EXPORT void zct_scale(s32 *p, u64 n, s32 scale_q16)
{
	zct_op_scale(p, n, scale_q16);
}

ZCT_EXPORT void zct_axpy(s32 *dst, const s32 *src, u64 n, s32 alpha_q16)
{
	zct_op_axpy(dst, src, n, alpha_q16);
}

ZCT_EXPORT void zct_sgd(s32 *w, const s32 *grad, s32 *mom, u64 n,
			s32 lr_q16, s32 mu_q16)
{
	zct_op_sgd(w, grad, mom, n, lr_q16, mu_q16);
}

ZCT_EXPORT void zct_blend(s32 *dst, const s32 *a, const s32 *b, u64 n,
			  s32 wa_q16, s32 wb_q16)
{
	zct_op_blend(dst, a, b, n, wa_q16, wb_q16);
}

ZCT_EXPORT void zct_quantize_i8(const s32 *w, s8 *q, u64 n, s32 inv_scale_q16)
{
	zct_op_quantize_i8(w, q, n, inv_scale_q16);
}

ZCT_EXPORT void zct_dequantize_i8(const s8 *q, s32 *w, u64 n, s32 scale_q16)
{
	zct_op_dequantize_i8(q, w, n, scale_q16);
}

ZCT_EXPORT s32 zct_l1_norm(const s32 *p, u64 n)
{
	return zct_op_l1_norm(p, n);
}

/* Exposed so tests can verify the scalar primitives independently. */
ZCT_EXPORT s32 zct_qmul_export(s32 a, s32 b)
{
	return zct_qmul(a, b);
}
