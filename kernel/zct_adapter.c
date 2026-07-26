// SPDX-License-Identifier: GPL-2.0
/*
 * zct_adapter.c - Zero-Cost Kernel-Space Adapter character device.
 *
 * The kernel-space half of the Zero-Cost Kernel-Space Adapter Tuning project.
 *
 * WHAT IT ACTUALLY DOES
 * ---------------------
 *  - Registers /dev/zct_adapter (misc char device).
 *  - Allocates a page-aligned buffer with vmalloc_user(), carved into N equal
 *    *slots* (weights / gradients / momentum / alternate adapters).
 *  - mmap()s that buffer into userspace via remap_vmalloc_range(): the pages the
 *    process touches ARE the kernel's pages. Zero copy, both directions.
 *  - Executes fixed-point tensor kernels directly on those shared pages via
 *    ZCT_IOC_EXEC -- gradient accumulation (AXPY), a fused SGD+momentum step,
 *    adapter blending, int8 quantize/dequantize, and an L1-norm reduction.
 *  - Supports adapter hot-swap: several LoRA slabs stay resident in distinct
 *    slots and the active one is selected with a single ioctl, no reload.
 *  - Publishes telemetry at /proc/zct_adapter.
 *
 * WHAT IT DOES NOT DO (and cannot)
 * --------------------------------
 *  - It does not train a neural network in the kernel. Autograd, attention and
 *    floating-point matmul stay in userspace (see ../tuning). The kernel FPU is
 *    not freely usable, which is why every kernel here is integer Q16.16.
 *  - It does not intercept userspace BLAS calls; a module cannot do that.
 *
 * The numerics live in zct_ops.h, which is compiled into this module AND into
 * userspace/libzct_ops.so, so the userspace fallback path is bit-identical to
 * the kernel path by construction rather than by careful re-implementation.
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
#include <linux/proc_fs.h>
#include <linux/seq_file.h>
#include <linux/overflow.h>

#include "zct_adapter.h"
#include "zct_ops.h"

/*
 * Buffer size in bytes. Default 8 MiB = 4 huge pages, so the default 4-slot
 * layout gives one 2 MiB huge-page-aligned slot each -- TLB friendly when
 * transparent huge pages are active.
 *   insmod zct_adapter.ko buf_size=16777216 n_slots=8
 */
static unsigned long buf_size = 8UL * 1024 * 1024;
module_param(buf_size, ulong, 0444);
MODULE_PARM_DESC(buf_size, "Shared buffer size in bytes (default 8 MiB)");

static unsigned int n_slots = 4;
module_param(n_slots, uint, 0444);
MODULE_PARM_DESC(n_slots, "Number of equal-sized slots (default 4)");

static void *zct_buf;			/* vmalloc_user'd shared buffer     */
static unsigned long slot_bytes;	/* bytes per slot                   */
static unsigned long slot_elems;	/* Q16.16 elements per slot         */
static u32 active_slot;			/* hot-swappable adapter selection  */
static struct zct_stats stats;
static u64 legacy_apply_count;
static DEFINE_MUTEX(zct_lock);		/* serialises all mutating work     */

/* ---- helpers ------------------------------------------------------------ */

static inline s32 *slot_s32(u32 slot)
{
	return (s32 *)((char *)zct_buf + (unsigned long)slot * slot_bytes);
}

static inline s8 *slot_s8(u32 slot)
{
	return (s8 *)((char *)zct_buf + (unsigned long)slot * slot_bytes);
}

/* Validate that [offset, offset+count) fits within a slot of `limit` elems. */
static int range_ok(u64 offset, u64 count, u64 limit)
{
	u64 end;

	if (check_add_overflow(offset, count, &end))
		return 0;
	return end <= limit;
}

static inline int slot_ok(u32 slot)
{
	return slot < n_slots;
}

/* ---- mmap: hand the process our actual kernel pages (zero-copy) ---------- */

static int zct_mmap(struct file *filp, struct vm_area_struct *vma)
{
	unsigned long len = vma->vm_end - vma->vm_start;

	if (vma->vm_pgoff != 0)
		return -EINVAL;
	if (len > buf_size)
		return -EINVAL;

	/*
	 * remap_vmalloc_range inserts each backing page of the vmalloc area into
	 * the user VMA, so the user pointer and the kernel pointer name the same
	 * physical pages. This is the zero copy that the whole project turns on.
	 */
	return remap_vmalloc_range(vma, zct_buf, 0);
}

/* ---- the unified operation dispatcher ----------------------------------- */

static long zct_exec(struct zct_op_req *r)
{
	u64 elems_touched = r->count;

	if (r->op >= ZCT_OP__MAX)
		return -EINVAL;
	if (r->count == 0)
		return 0;

	switch (r->op) {
	case ZCT_OP_SCALE:
		if (!slot_ok(r->dst_slot) ||
		    !range_ok(r->offset, r->count, slot_elems))
			return -EINVAL;
		zct_op_scale(slot_s32(r->dst_slot) + r->offset, r->count,
			     r->arg0_q16);
		break;

	case ZCT_OP_AXPY:
		if (!slot_ok(r->dst_slot) || !slot_ok(r->src_slot) ||
		    !range_ok(r->offset, r->count, slot_elems))
			return -EINVAL;
		zct_op_axpy(slot_s32(r->dst_slot) + r->offset,
			    slot_s32(r->src_slot) + r->offset,
			    r->count, r->arg0_q16);
		elems_touched *= 2;
		break;

	case ZCT_OP_SGD:
		if (!slot_ok(r->dst_slot) || !slot_ok(r->src_slot) ||
		    !slot_ok(r->aux_slot) ||
		    !range_ok(r->offset, r->count, slot_elems))
			return -EINVAL;
		zct_op_sgd(slot_s32(r->dst_slot) + r->offset,
			   slot_s32(r->src_slot) + r->offset,
			   slot_s32(r->aux_slot) + r->offset,
			   r->count, r->arg0_q16, r->arg1_q16);
		elems_touched *= 3;
		break;

	case ZCT_OP_BLEND:
		if (!slot_ok(r->dst_slot) || !slot_ok(r->src_slot) ||
		    !slot_ok(r->aux_slot) ||
		    !range_ok(r->offset, r->count, slot_elems))
			return -EINVAL;
		zct_op_blend(slot_s32(r->dst_slot) + r->offset,
			     slot_s32(r->src_slot) + r->offset,
			     slot_s32(r->aux_slot) + r->offset,
			     r->count, r->arg0_q16, r->arg1_q16);
		elems_touched *= 3;
		break;

	case ZCT_OP_QUANTIZE_I8:
		/* dst holds int8, so its bound is slot_bytes, not slot_elems. */
		if (!slot_ok(r->dst_slot) || !slot_ok(r->src_slot) ||
		    !range_ok(r->offset, r->count, slot_elems) ||
		    !range_ok(r->offset, r->count, slot_bytes))
			return -EINVAL;
		zct_op_quantize_i8(slot_s32(r->src_slot) + r->offset,
				   slot_s8(r->dst_slot) + r->offset,
				   r->count, r->arg0_q16);
		break;

	case ZCT_OP_DEQUANT_I8:
		if (!slot_ok(r->dst_slot) || !slot_ok(r->src_slot) ||
		    !range_ok(r->offset, r->count, slot_elems) ||
		    !range_ok(r->offset, r->count, slot_bytes))
			return -EINVAL;
		zct_op_dequantize_i8(slot_s8(r->src_slot) + r->offset,
				     slot_s32(r->dst_slot) + r->offset,
				     r->count, r->arg0_q16);
		break;

	case ZCT_OP_L1_NORM:
		if (!slot_ok(r->src_slot) ||
		    !range_ok(r->offset, r->count, slot_elems))
			return -EINVAL;
		r->result = zct_op_l1_norm(slot_s32(r->src_slot) + r->offset,
					   r->count);
		break;

	default:
		return -EINVAL;
	}

	stats.ops_total++;
	stats.op_count[r->op]++;
	stats.elems_total += r->count;
	/*
	 * Every element read or written here would otherwise have crossed the
	 * syscall boundary twice (out and back). Recording it makes the benefit
	 * of the shared mapping measurable rather than merely asserted.
	 */
	stats.bytes_zero_copied += elems_touched * sizeof(s32);
	return 0;
}

/* ---- legacy v0.1 path (kept so old clients keep working) ---------------- */

static long zct_apply_scale_legacy(const struct zct_scale_req *req)
{
	u64 end;

	if (check_add_overflow(req->offset, req->count, &end))
		return -EINVAL;

	switch (req->dtype) {
	case ZCT_DTYPE_S32:
		if (end > buf_size / sizeof(s32))
			return -EINVAL;
		zct_op_scale((s32 *)zct_buf + req->offset, req->count,
			     req->scale_q16);
		break;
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

	legacy_apply_count++;
	return 0;
}

/* ---- ioctl dispatch ------------------------------------------------------ */

static long zct_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
	void __user *uarg = (void __user *)arg;
	long ret = 0;

	if (_IOC_TYPE(cmd) != ZCT_IOC_MAGIC)
		return -ENOTTY;

	switch (cmd) {
	case ZCT_IOC_GET_INFO: {
		struct zct_info info = {
			.buf_size = buf_size,
			.page_size = PAGE_SIZE,
			.apply_count = legacy_apply_count,
		};

		if (copy_to_user(uarg, &info, sizeof(info)))
			ret = -EFAULT;
		break;
	}
	case ZCT_IOC_APPLY_SCALE: {
		struct zct_scale_req req;

		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;
		mutex_lock(&zct_lock);
		ret = zct_apply_scale_legacy(&req);
		mutex_unlock(&zct_lock);
		break;
	}
	case ZCT_IOC_ZERO:
		mutex_lock(&zct_lock);
		memset(zct_buf, 0, buf_size);
		mutex_unlock(&zct_lock);
		break;

	case ZCT_IOC_EXEC: {
		struct zct_op_req req;

		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;
		mutex_lock(&zct_lock);
		ret = zct_exec(&req);
		mutex_unlock(&zct_lock);
		if (ret == 0 && copy_to_user(uarg, &req, sizeof(req)))
			ret = -EFAULT;
		break;
	}
	case ZCT_IOC_GET_LAYOUT: {
		struct zct_layout lay = {
			.buf_size = buf_size,
			.n_slots = n_slots,
			.slot_bytes = slot_bytes,
			.slot_elems = slot_elems,
			.page_size = PAGE_SIZE,
			.active_slot = active_slot,
		};

		if (copy_to_user(uarg, &lay, sizeof(lay)))
			ret = -EFAULT;
		break;
	}
	case ZCT_IOC_SET_ACTIVE: {
		u32 slot;

		if (copy_from_user(&slot, uarg, sizeof(slot)))
			return -EFAULT;
		if (slot >= n_slots)
			return -EINVAL;
		mutex_lock(&zct_lock);
		active_slot = slot;
		stats.slot_switches++;
		mutex_unlock(&zct_lock);
		break;
	}
	case ZCT_IOC_GET_STATS:
		if (copy_to_user(uarg, &stats, sizeof(stats)))
			ret = -EFAULT;
		break;

	default:
		ret = -ENOTTY;
	}

	return ret;
}

/* ---- /proc/zct_adapter telemetry ---------------------------------------- */

static const char *const op_names[ZCT_OP__MAX] = {
	"scale", "axpy", "sgd", "blend", "quantize_i8", "dequant_i8", "l1_norm",
};

static int zct_proc_show(struct seq_file *m, void *v)
{
	int i;

	seq_printf(m, "buf_size_bytes    %lu\n", buf_size);
	seq_printf(m, "pages             %lu\n", buf_size / PAGE_SIZE);
	seq_printf(m, "n_slots           %u\n", n_slots);
	seq_printf(m, "slot_bytes        %lu\n", slot_bytes);
	seq_printf(m, "slot_elems        %lu\n", slot_elems);
	seq_printf(m, "active_slot       %u\n", active_slot);
	seq_printf(m, "slot_switches     %llu\n", stats.slot_switches);
	seq_printf(m, "ops_total         %llu\n", stats.ops_total);
	seq_printf(m, "elems_total       %llu\n", stats.elems_total);
	seq_printf(m, "bytes_zero_copied %llu\n", stats.bytes_zero_copied);
	seq_printf(m, "legacy_applies    %llu\n", legacy_apply_count);
	for (i = 0; i < ZCT_OP__MAX; i++)
		seq_printf(m, "op.%-14s %llu\n", op_names[i], stats.op_count[i]);
	return 0;
}

static int zct_proc_open(struct inode *inode, struct file *file)
{
	return single_open(file, zct_proc_show, NULL);
}

static const struct proc_ops zct_proc_ops = {
	.proc_open    = zct_proc_open,
	.proc_read    = seq_read,
	.proc_lseek   = seq_lseek,
	.proc_release = single_release,
};

/* ---- device plumbing ----------------------------------------------------- */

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
	.mode  = 0666,	/* permissive for demos; tighten in production */
};

static int __init zct_init(void)
{
	int err;

	if (n_slots == 0)
		return -EINVAL;

	/* Page-align the whole buffer, then give every slot a whole number of
	 * pages so slots stay independently mappable and huge-page friendly.
	 */
	buf_size = PAGE_ALIGN(buf_size);
	slot_bytes = PAGE_ALIGN(buf_size / n_slots);
	if (slot_bytes == 0)
		return -EINVAL;
	buf_size = slot_bytes * n_slots;
	slot_elems = slot_bytes / sizeof(s32);

	zct_buf = vmalloc_user(buf_size);
	if (!zct_buf)
		return -ENOMEM;

	err = misc_register(&zct_misc);
	if (err) {
		vfree(zct_buf);
		zct_buf = NULL;
		return err;
	}

	proc_create(ZCT_PROC_NAME, 0444, NULL, &zct_proc_ops);

	pr_info("zct_adapter: loaded, /dev/%s, %lu bytes, %u slots x %lu bytes (%lu elems)\n",
		ZCT_DEVICE_NAME, buf_size, n_slots, slot_bytes, slot_elems);
	return 0;
}

static void __exit zct_exit(void)
{
	remove_proc_entry(ZCT_PROC_NAME, NULL);
	misc_deregister(&zct_misc);
	vfree(zct_buf);
	zct_buf = NULL;
	pr_info("zct_adapter: unloaded\n");
}

module_init(zct_init);
module_exit(zct_exit);

MODULE_LICENSE("GPL");
MODULE_AUTHOR("Abhishek Mittal");
MODULE_DESCRIPTION("Zero-copy slotted tensor buffer with in-kernel fixed-point adapter ops");
MODULE_VERSION("0.2");
