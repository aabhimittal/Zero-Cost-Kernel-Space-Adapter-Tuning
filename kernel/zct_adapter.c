// SPDX-License-Identifier: GPL-2.0
/*
 * zct_adapter.c - Zero-Cost Kernel-Space Adapter character device.
 *
 * An educational Loadable Kernel Module that backs the "kernel-space" side of
 * the Zero-Cost Kernel-Space Adapter Tuning project.
 *
 * What it actually does (honestly)
 * --------------------------------
 *  - Registers a misc character device at /dev/zct_adapter.
 *  - Allocates a contiguous, page-aligned kernel buffer with vmalloc_user().
 *  - Lets userspace mmap() that buffer for TRUE zero-copy sharing: the pages the
 *    process touches ARE the kernel's pages. No copy_to_user / copy_from_user is
 *    involved for the data itself.
 *  - Exposes an ioctl (ZCT_IOC_APPLY_SCALE) that performs an in-place fixed-point
 *    scale over a region of that shared buffer, demonstrating how a "tensor
 *    adjustment" can be executed by a kernel routine directly on the mapped
 *    memory, with zero data marshalling.
 *
 * What it does NOT do (and cannot)
 * --------------------------------
 *  - It does not train a neural network in the kernel. Backprop, autograd and
 *    floating-point matmul live in userspace (see ../tuning). The kernel FPU is
 *    not freely usable, which is why the transform here is integer Q16.16.
 *  - It does not intercept userspace BLAS calls. That is not possible from a
 *    module; matmul happens in userspace libraries.
 *
 * This module is intentionally simple and safe to read. Build it against your
 * running kernel's headers (see Makefile) and load on a real Linux host.
 */

#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/init.h>
#include <linux/fs.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/vmalloc.h>
#include <linux/uaccess.h>
#include <linux/mutex.h>
#include <linux/slab.h>

#include "zct_adapter.h"

/*
 * Buffer size in bytes. Default 2 MiB so it aligns with an x86-64 huge page,
 * which keeps the mapping TLB-friendly when transparent huge pages are in use.
 * Override at load time:  insmod zct_adapter.ko buf_size=4194304
 */
static unsigned long buf_size = 2UL * 1024 * 1024;
module_param(buf_size, ulong, 0444);
MODULE_PARM_DESC(buf_size, "Shared buffer size in bytes (default 2 MiB)");

static void *zct_buf;            /* vmalloc_user'd shared buffer            */
static u64 zct_apply_count;      /* number of APPLY_SCALE ops performed     */
static DEFINE_MUTEX(zct_lock);   /* serialise ioctl transforms              */

/* ---- mmap: hand the process our actual kernel pages (zero-copy) ---------- */

static int zct_mmap(struct file *filp, struct vm_area_struct *vma)
{
	unsigned long len = vma->vm_end - vma->vm_start;

	if (vma->vm_pgoff != 0)
		return -EINVAL;
	if (len > buf_size)
		return -EINVAL;

	/*
	 * remap_vmalloc_range walks the vmalloc area and inserts each backing
	 * page into the user VMA. The user pointer and the kernel pointer then
	 * refer to the same physical pages -> zero copy.
	 */
	return remap_vmalloc_range(vma, zct_buf, 0);
}

/* ---- the in-kernel "tensor adjustment" ---------------------------------- */

static long zct_apply_scale(const struct zct_scale_req *req)
{
	u64 end;

	/* Overflow-safe bound check against the buffer. */
	if (check_add_overflow(req->offset, req->count, &end))
		return -EINVAL;

	switch (req->dtype) {
	case ZCT_DTYPE_S32: {
		s32 *p = (s32 *)zct_buf;
		u64 i;

		if (end > buf_size / sizeof(s32))
			return -EINVAL;
		/*
		 * Q16.16 fixed-point multiply: (val * scale_q16) >> 16.
		 * 64-bit intermediate avoids overflow for typical magnitudes.
		 */
		for (i = req->offset; i < end; i++) {
			s64 v = (s64)p[i] * (s64)req->scale_q16;

			p[i] = (s32)(v >> 16);
		}
		break;
	}
	case ZCT_DTYPE_U8: {
		u8 *p = (u8 *)zct_buf;
		u64 i;

		if (end > buf_size)
			return -EINVAL;
		for (i = req->offset; i < end; i++) {
			s64 v = ((s64)p[i] * (s64)req->scale_q16) >> 16;

			if (v < 0)
				v = 0;
			if (v > 255)
				v = 255;
			p[i] = (u8)v;
		}
		break;
	}
	default:
		return -EINVAL;
	}

	zct_apply_count++;
	return 0;
}

/* ---- ioctl dispatch ------------------------------------------------------ */

static long zct_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
	long ret = 0;

	if (_IOC_TYPE(cmd) != ZCT_IOC_MAGIC)
		return -ENOTTY;

	switch (cmd) {
	case ZCT_IOC_GET_INFO: {
		struct zct_info info = {
			.buf_size = buf_size,
			.page_size = PAGE_SIZE,
			.apply_count = zct_apply_count,
		};

		if (copy_to_user((void __user *)arg, &info, sizeof(info)))
			ret = -EFAULT;
		break;
	}
	case ZCT_IOC_APPLY_SCALE: {
		struct zct_scale_req req;

		if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
			return -EFAULT;
		mutex_lock(&zct_lock);
		ret = zct_apply_scale(&req);
		mutex_unlock(&zct_lock);
		break;
	}
	case ZCT_IOC_ZERO:
		mutex_lock(&zct_lock);
		memset(zct_buf, 0, buf_size);
		mutex_unlock(&zct_lock);
		break;
	default:
		ret = -ENOTTY;
	}

	return ret;
}

static const struct file_operations zct_fops = {
	.owner          = THIS_MODULE,
	.mmap           = zct_mmap,
	.unlocked_ioctl = zct_ioctl,
	.compat_ioctl   = zct_ioctl,
	.llseek         = noop_llseek,
};

static struct miscdevice zct_misc = {
	.minor = MISC_DYNAMIC_MINOR,
	.name  = ZCT_DEVICE_NAME,
	.fops  = &zct_fops,
	.mode  = 0666,	/* allow unprivileged demo use; tighten in production */
};

static int __init zct_init(void)
{
	int err;

	/* Round up to a page so mmap of the whole buffer is exact. */
	buf_size = PAGE_ALIGN(buf_size);

	zct_buf = vmalloc_user(buf_size);
	if (!zct_buf)
		return -ENOMEM;

	err = misc_register(&zct_misc);
	if (err) {
		vfree(zct_buf);
		zct_buf = NULL;
		return err;
	}

	pr_info("zct_adapter: loaded, /dev/%s, buf_size=%lu bytes (%lu pages)\n",
		ZCT_DEVICE_NAME, buf_size, buf_size / PAGE_SIZE);
	return 0;
}

static void __exit zct_exit(void)
{
	misc_deregister(&zct_misc);
	vfree(zct_buf);
	zct_buf = NULL;
	pr_info("zct_adapter: unloaded\n");
}

module_init(zct_init);
module_exit(zct_exit);

MODULE_LICENSE("GPL");
MODULE_AUTHOR("Abhishek Mittal");
MODULE_DESCRIPTION("Zero-copy mmap shared buffer with in-kernel tensor adjust");
MODULE_VERSION("0.1");
