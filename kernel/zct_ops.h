/* SPDX-License-Identifier: GPL-2.0 */
/*
 * zct_ops.h - Shared fixed-point tensor kernels.
 *
 * THE POINT OF THIS FILE
 * ----------------------
 * This header is compiled into BOTH:
 *   1. the kernel module        (kernel/zct_adapter.c, __KERNEL__ defined), and
 *   2. a userspace shared lib   (userspace/libzct_ops.c -> libzct_ops.so).
 *
 * So the "userspace fallback" path is not a hand-written re-implementation of
 * the kernel's math that can silently drift -- it is *literally the same
 * machine code compiled twice*. Bit-exact parity is guaranteed by construction,
 * and userspace/test_parity.py asserts it.
 *
 * That also means these numeric kernels are unit-testable on any machine with a
 * C compiler, with no kernel headers and no root -- the out-of-tree analogue of
 * an in-tree KUnit host test.
 *
 * NUMERIC MODEL
 * -------------
 * Everything is Q16.16 signed fixed point (see ZCT_Q16_SHIFT). The kernel FPU
 * is not freely usable in module context (it needs kernel_fpu_begin/end and is
 * discouraged), so all arithmetic here is integer-only, using 64-bit
 * intermediates to avoid overflow on the multiply before the shift back down.
 *
 * CONSTRAINTS FOR CODE IN THIS FILE
 * ---------------------------------
 *  - No libc, no kernel API, no allocation, no floating point, no globals.
 *  - Only fixed-width integer types and plain loops.
 *  - Every function must be `static inline` and side-effect-free apart from
 *    writing through its output pointer.
 */
#ifndef _ZCT_OPS_H
#define _ZCT_OPS_H

#ifdef __KERNEL__
#include <linux/types.h>
#else
#include <stdint.h>
typedef int8_t   s8;
typedef uint8_t  u8;
typedef int32_t  s32;
typedef uint32_t u32;
typedef int64_t  s64;
typedef uint64_t u64;
#endif

/* Q16.16: 16 integer bits, 16 fractional bits. */
#define ZCT_Q16_SHIFT 16
#define ZCT_Q16_UNIT  (1 << ZCT_Q16_SHIFT)

/* Saturating narrow from a 64-bit intermediate back to Q16.16. */
static inline s32 zct_sat_s32(s64 v)
{
	if (v > (s64)0x7fffffff)
		return (s32)0x7fffffff;
	if (v < -(s64)0x80000000)
		return (s32)(-(s64)0x80000000);
	return (s32)v;
}

/* Round-to-nearest arithmetic shift right (ties away from zero). */
static inline s64 zct_rshift_round(s64 v, int shift)
{
	s64 half = (s64)1 << (shift - 1);

	return v >= 0 ? (v + half) >> shift : -(((-v) + half) >> shift);
}

/* Q16.16 multiply: (a * b) >> 16, rounded and saturated. */
static inline s32 zct_qmul(s32 a, s32 b)
{
	return zct_sat_s32(zct_rshift_round((s64)a * (s64)b, ZCT_Q16_SHIFT));
}

/* ---------------------------------------------------------------------------
 * Elementwise kernels. All operate on Q16.16 arrays of length n.
 * ------------------------------------------------------------------------- */

/* p[i] *= scale   -- the original "tensor adjustment". */
static inline void zct_op_scale(s32 *p, u64 n, s32 scale_q16)
{
	u64 i;

	for (i = 0; i < n; i++)
		p[i] = zct_qmul(p[i], scale_q16);
}

/*
 * dst[i] += src[i] * alpha   -- fused AXPY.
 *
 * This is the real "gradient accumulation routed through a zero-copy kernel
 * operation": a training step's gradient slab is accumulated into the running
 * accumulator without ever leaving the shared mapping.
 */
static inline void zct_op_axpy(s32 *dst, const s32 *src, u64 n, s32 alpha_q16)
{
	u64 i;

	for (i = 0; i < n; i++)
		dst[i] = zct_sat_s32((s64)dst[i] + (s64)zct_qmul(src[i], alpha_q16));
}

/*
 * SGD with optional classical momentum, fused into one pass:
 *     mom[i] = mu * mom[i] + grad[i]
 *     w[i]  -= lr * mom[i]
 *
 * Pass mu_q16 == 0 for plain SGD (mom is then just grad). Keeping the update
 * fused means weights, gradients and momentum are all touched once per element,
 * which is what makes it worth doing on the shared buffer at all.
 */
static inline void zct_op_sgd(s32 *w, const s32 *grad, s32 *mom, u64 n,
			      s32 lr_q16, s32 mu_q16)
{
	u64 i;

	for (i = 0; i < n; i++) {
		s32 m = zct_sat_s32((s64)zct_qmul(mom[i], mu_q16) + (s64)grad[i]);

		mom[i] = m;
		w[i] = zct_sat_s32((s64)w[i] - (s64)zct_qmul(m, lr_q16));
	}
}

/*
 * Weighted blend of two adapter slabs:
 *     dst[i] = a[i]*wa + b[i]*wb
 *
 * This is what makes zero-copy multi-adapter composition possible: two LoRA
 * adapters resident in different slots of the same mapping are combined in
 * place, with no marshalling and no temporary allocation.
 */
static inline void zct_op_blend(s32 *dst, const s32 *a, const s32 *b, u64 n,
				s32 wa_q16, s32 wb_q16)
{
	u64 i;

	for (i = 0; i < n; i++)
		dst[i] = zct_sat_s32((s64)zct_qmul(a[i], wa_q16) +
				     (s64)zct_qmul(b[i], wb_q16));
}

/*
 * Symmetric int8 quantization: q[i] = clamp(round(w[i] * inv_scale), -127, 127).
 *
 * w is Q16.16 and inv_scale is Q16.16, so the product is Q32.32; shifting down
 * by 2*16 yields a plain integer. Mirrors the GGUF-style symmetric per-tensor
 * scheme closely enough to be a faithful demonstration.
 */
static inline void zct_op_quantize_i8(const s32 *w, s8 *q, u64 n, s32 inv_scale_q16)
{
	u64 i;

	for (i = 0; i < n; i++) {
		s64 v = zct_rshift_round((s64)w[i] * (s64)inv_scale_q16,
					 2 * ZCT_Q16_SHIFT);

		if (v > 127)
			v = 127;
		if (v < -127)
			v = -127;
		q[i] = (s8)v;
	}
}

/* Inverse of the above: w[i] = q[i] * scale. */
static inline void zct_op_dequantize_i8(const s8 *q, s32 *w, u64 n, s32 scale_q16)
{
	u64 i;

	for (i = 0; i < n; i++)
		w[i] = zct_sat_s32((s64)q[i] * (s64)scale_q16);
}

/*
 * Sum of absolute values, returned as Q16.16 saturated -- used to report
 * adapter magnitude (an L1 norm) without copying the slab out to userspace.
 */
static inline s32 zct_op_l1_norm(const s32 *p, u64 n)
{
	s64 acc = 0;
	u64 i;

	for (i = 0; i < n; i++)
		acc += p[i] < 0 ? -(s64)p[i] : (s64)p[i];
	return zct_sat_s32(acc);
}

#endif /* _ZCT_OPS_H */
