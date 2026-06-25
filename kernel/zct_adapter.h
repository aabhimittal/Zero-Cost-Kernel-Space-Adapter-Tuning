/* SPDX-License-Identifier: GPL-2.0 */
/*
 * zct_adapter.h - Shared ABI for the Zero-Cost Kernel-Space Adapter device.
 *
 * This header is included by BOTH the kernel module (zct_adapter.c) and the
 * userspace clients (test_device.c, zct_shm.py mirrors these constants). It
 * defines the ioctl command numbers and the structures passed across the
 * kernel/userspace boundary.
 *
 * Concept
 * -------
 * The module exposes a single page-aligned buffer that userspace maps with
 * mmap() for ZERO-COPY access (no read()/write() round trips). An ioctl lets
 * the kernel apply an in-place transform on that very buffer, demonstrating how
 * "tensor adjustments" can be routed through a kernel operation without copying
 * data back and forth across the syscall boundary.
 */
#ifndef _ZCT_ADAPTER_H
#define _ZCT_ADAPTER_H

#ifdef __KERNEL__
#include <linux/types.h>
#include <linux/ioctl.h>
#else
#include <stdint.h>
#include <sys/ioctl.h>
/* Provide kernel-style fixed-width aliases for userspace. */
typedef uint8_t  __u8;
typedef uint32_t __u32;
typedef uint64_t __u64;
typedef int32_t  __s32;
#endif

#define ZCT_DEVICE_NAME   "zct_adapter"
#define ZCT_DEVICE_PATH   "/dev/zct_adapter"

/* ioctl magic number (arbitrary, see Documentation/userspace-api/ioctl). */
#define ZCT_IOC_MAGIC     'Z'

/*
 * Element data type for the in-kernel transform. We keep the kernel side
 * integer-only on purpose: the FPU is not freely usable in kernel context, so a
 * fixed-point (Q16.16) scale demonstrates the mechanism without kernel_fpu_*.
 */
enum zct_dtype {
	ZCT_DTYPE_S32 = 0,	/* signed 32-bit integers (fixed-point friendly) */
	ZCT_DTYPE_U8  = 1,	/* unsigned bytes (e.g. quantized weights)       */
};

/*
 * Argument for ZCT_IOC_APPLY_SCALE.
 *
 * scale_q16 is a Q16.16 fixed-point multiplier (e.g. 0x00018000 == 1.5). The
 * kernel multiplies every element in [offset, offset+count) of the shared
 * buffer by this scale, in place. This stands in for "apply a LoRA delta /
 * gradient-scaled adjustment" entirely on the shared, zero-copy buffer.
 */
struct zct_scale_req {
	__u64 offset;		/* element offset into the buffer            */
	__u64 count;		/* number of elements to transform           */
	__u32 dtype;		/* enum zct_dtype                            */
	__s32 scale_q16;	/* Q16.16 fixed-point scale factor           */
};

/* Info reported back to userspace about the shared buffer. */
struct zct_info {
	__u64 buf_size;		/* total mapped buffer size in bytes         */
	__u64 page_size;	/* kernel PAGE_SIZE                          */
	__u64 apply_count;	/* how many APPLY_SCALE ops have run         */
};

#define ZCT_IOC_GET_INFO     _IOR(ZCT_IOC_MAGIC, 1, struct zct_info)
#define ZCT_IOC_APPLY_SCALE  _IOW(ZCT_IOC_MAGIC, 2, struct zct_scale_req)
#define ZCT_IOC_ZERO         _IO(ZCT_IOC_MAGIC, 3)

/* Q16.16 helpers shared by both sides. */
#define ZCT_Q16_ONE          (1 << 16)
#define ZCT_FLOAT_TO_Q16(f)  ((__s32)((f) * (double)ZCT_Q16_ONE))

#endif /* _ZCT_ADAPTER_H */
