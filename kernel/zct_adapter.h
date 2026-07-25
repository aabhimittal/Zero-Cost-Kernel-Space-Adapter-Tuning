/* SPDX-License-Identifier: GPL-2.0 */
/*
 * zct_adapter.h - Shared ABI for the Zero-Cost Kernel-Space Adapter device.
 *
 * Included by the kernel module (zct_adapter.c), the C harnesses in
 * userspace/, and mirrored constant-for-constant by userspace/zct_shm.py.
 *
 * MEMORY MODEL
 * ------------
 * The module owns one page-aligned buffer that userspace maps with mmap() for
 * zero-copy access. That buffer is divided into N equal *slots*:
 *
 *   +-----------+-----------+-----------+-----------+
 *   |  slot 0   |  slot 1   |  slot 2   |  slot 3   |   <- one mmap, no copies
 *   +-----------+-----------+-----------+-----------+
 *     weights     gradient    momentum    adapter B
 *
 * Slots let a whole training/serving workflow live inside a single mapping:
 * accumulate gradients into slot 1, run a fused SGD step against slots 0/1/2,
 * or blend two resident LoRA adapters (slot 0 and slot 3) into a third -- all
 * without marshalling tensors across the syscall boundary.
 *
 * OPERATION MODEL
 * ---------------
 * Rather than one ioctl per math routine, there is a single ZCT_IOC_EXEC that
 * takes a `struct zct_op_req` naming an opcode and its slot operands. New
 * kernels can be added without burning new ioctl numbers, and userspace has one
 * code path to maintain. The numerics themselves live in zct_ops.h, which is
 * compiled into both the module and userspace/libzct_ops.so so both sides are
 * bit-identical.
 */
#ifndef _ZCT_ADAPTER_H
#define _ZCT_ADAPTER_H

#ifdef __KERNEL__
#include <linux/types.h>
#include <linux/ioctl.h>
#else
#include <stdint.h>
#include <sys/ioctl.h>
typedef uint8_t  __u8;
typedef uint32_t __u32;
typedef uint64_t __u64;
typedef int32_t  __s32;
typedef int64_t  __s64;
#endif

#define ZCT_DEVICE_NAME   "zct_adapter"
#define ZCT_DEVICE_PATH   "/dev/zct_adapter"
#define ZCT_PROC_NAME     "zct_adapter"
#define ZCT_PROC_PATH     "/proc/zct_adapter"

#define ZCT_IOC_MAGIC     'Z'

/* Element data type for legacy ZCT_IOC_APPLY_SCALE. */
enum zct_dtype {
	ZCT_DTYPE_S32 = 0,	/* Q16.16 fixed point (the native type) */
	ZCT_DTYPE_U8  = 1,	/* unsigned bytes (quantized weights)   */
};

/*
 * Opcodes for ZCT_IOC_EXEC. Operand meaning per opcode:
 *
 *  SCALE        dst        *= arg0
 *  AXPY         dst        += src * arg0            (gradient accumulation)
 *  SGD          dst(w)     -= arg0 * (aux(mom) = arg1*aux + src(grad))
 *  BLEND        dst         = src*arg0 + aux*arg1   (adapter composition)
 *  QUANTIZE_I8  dst(int8)   = clamp(round(src * arg0))
 *  DEQUANT_I8   dst         = src(int8) * arg0
 *  L1_NORM      result      = sum(|src|)            (read-only reduction)
 */
enum zct_op {
	ZCT_OP_SCALE       = 0,
	ZCT_OP_AXPY        = 1,
	ZCT_OP_SGD         = 2,
	ZCT_OP_BLEND       = 3,
	ZCT_OP_QUANTIZE_I8 = 4,
	ZCT_OP_DEQUANT_I8  = 5,
	ZCT_OP_L1_NORM     = 6,
	ZCT_OP__MAX        = 7,
};

/* Unified operation request. All offsets/counts are in *elements*, per slot. */
struct zct_op_req {
	__u32 op;		/* enum zct_op                              */
	__u32 dst_slot;		/* destination slot index                   */
	__u32 src_slot;		/* primary source slot                      */
	__u32 aux_slot;		/* secondary source (momentum / operand B)  */
	__u64 offset;		/* element offset within each slot          */
	__u64 count;		/* number of elements to process            */
	__s32 arg0_q16;		/* scale / alpha / lr / weight A            */
	__s32 arg1_q16;		/* momentum mu / weight B                   */
	__s64 result;		/* OUT: reductions write their value here   */
};

/* Slot geometry, so userspace can compute its own views into the mapping. */
struct zct_layout {
	__u64 buf_size;		/* total mapped bytes                       */
	__u64 n_slots;		/* number of slots                          */
	__u64 slot_bytes;	/* bytes per slot                           */
	__u64 slot_elems;	/* Q16.16 elements per slot                 */
	__u64 page_size;	/* kernel PAGE_SIZE                         */
	__u32 active_slot;	/* currently selected adapter slot          */
	__u32 _pad;
};

/* Telemetry, also rendered human-readably at /proc/zct_adapter. */
struct zct_stats {
	__u64 ops_total;		    /* ZCT_IOC_EXEC calls served     */
	__u64 elems_total;		    /* elements processed in kernel  */
	__u64 bytes_zero_copied;	    /* bytes touched without a copy  */
	__u64 op_count[ZCT_OP__MAX];	    /* per-opcode counters           */
	__u64 slot_switches;		    /* adapter hot-swaps             */
};

/* Legacy (v0.1) request kept for ABI compatibility with ZCT_IOC_APPLY_SCALE. */
struct zct_scale_req {
	__u64 offset;
	__u64 count;
	__u32 dtype;
	__s32 scale_q16;
};

/* Info reported by the original ZCT_IOC_GET_INFO. */
struct zct_info {
	__u64 buf_size;
	__u64 page_size;
	__u64 apply_count;
};

#define ZCT_IOC_GET_INFO     _IOR(ZCT_IOC_MAGIC, 1, struct zct_info)
#define ZCT_IOC_APPLY_SCALE  _IOW(ZCT_IOC_MAGIC, 2, struct zct_scale_req)
#define ZCT_IOC_ZERO         _IO(ZCT_IOC_MAGIC, 3)
#define ZCT_IOC_EXEC         _IOWR(ZCT_IOC_MAGIC, 4, struct zct_op_req)
#define ZCT_IOC_GET_LAYOUT   _IOR(ZCT_IOC_MAGIC, 5, struct zct_layout)
#define ZCT_IOC_SET_ACTIVE   _IOW(ZCT_IOC_MAGIC, 6, __u32)
#define ZCT_IOC_GET_STATS    _IOR(ZCT_IOC_MAGIC, 7, struct zct_stats)

/* Q16.16 helpers shared by both sides. */
#define ZCT_Q16_ONE          (1 << 16)
#define ZCT_FLOAT_TO_Q16(f)  ((__s32)((f) * (double)ZCT_Q16_ONE))

#endif /* _ZCT_ADAPTER_H */
