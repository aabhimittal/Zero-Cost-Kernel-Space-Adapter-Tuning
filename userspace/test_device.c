// SPDX-License-Identifier: GPL-2.0
/*
 * test_device.c - C harness exercising /dev/zct_adapter end to end.
 *
 * Build:  make -C userspace test_device      (or cc -I../kernel ...)
 * Run  :  ./test_device                      (requires the module loaded)
 *
 * Every check writes through the mmap and verifies through the SAME mapping,
 * so a pass proves the kernel transformed the very pages userspace holds --
 * no copy in either direction.
 *
 * It also cross-checks each kernel result against zct_ops.h compiled locally
 * into this binary. Because the module compiles that same header, any
 * disagreement means a real defect (stale .ko, struct packing drift, a bad
 * bounds check) rather than an expected numerical difference.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/ioctl.h>

#include "zct_adapter.h"
#include "zct_ops.h"

static int failures;

static void check(const char *name, const s32 *got, const s32 *want, u64 n)
{
	u64 i;

	for (i = 0; i < n; i++) {
		if (got[i] != want[i]) {
			printf("  FAIL %s: [%llu] got %d want %d\n", name,
			       (unsigned long long)i, got[i], want[i]);
			failures++;
			return;
		}
	}
	printf("  ok   %s\n", name);
}

static long exec_op(int fd, struct zct_op_req *r)
{
	if (ioctl(fd, ZCT_IOC_EXEC, r)) {
		perror("  ioctl EXEC");
		failures++;
		return -1;
	}
	return 0;
}

int main(void)
{
	const u64 n = 64;
	struct zct_layout lay;
	struct zct_stats st;
	s32 *base, *s0, *s1, *s2, *s3;
	s32 ref[64], mom_ref[64], seed[64], grad[64];
	u64 i;
	int fd;

	fd = open(ZCT_DEVICE_PATH, O_RDWR);
	if (fd < 0) {
		perror("open " ZCT_DEVICE_PATH);
		fprintf(stderr, "Is the module loaded?  sudo insmod zct_adapter.ko\n");
		return 1;
	}

	if (ioctl(fd, ZCT_IOC_GET_LAYOUT, &lay)) {
		perror("ioctl GET_LAYOUT");
		return 1;
	}
	printf("layout: buf=%llu bytes, %llu slots x %llu bytes (%llu elems), page=%llu\n",
	       (unsigned long long)lay.buf_size, (unsigned long long)lay.n_slots,
	       (unsigned long long)lay.slot_bytes, (unsigned long long)lay.slot_elems,
	       (unsigned long long)lay.page_size);

	if (lay.n_slots < 4) {
		fprintf(stderr, "need >= 4 slots; reload with n_slots=4\n");
		return 1;
	}

	base = mmap(NULL, lay.buf_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (base == MAP_FAILED) {
		perror("mmap");
		return 1;
	}
	s0 = base;
	s1 = (s32 *)((char *)base + 1 * lay.slot_bytes);
	s2 = (s32 *)((char *)base + 2 * lay.slot_bytes);
	s3 = (s32 *)((char *)base + 3 * lay.slot_bytes);

	for (i = 0; i < n; i++) {
		seed[i] = (s32)((i * 7919) % 100000) - 50000;
		grad[i] = (s32)((i * 5227) % 40000) - 20000;
	}

	/* --- SCALE ---------------------------------------------------------- */
	memcpy(s0, seed, n * sizeof(s32));
	memcpy(ref, seed, n * sizeof(s32));
	zct_op_scale(ref, n, ZCT_FLOAT_TO_Q16(1.75));
	{
		struct zct_op_req r = { .op = ZCT_OP_SCALE, .dst_slot = 0,
					.count = n, .arg0_q16 = ZCT_FLOAT_TO_Q16(1.75) };
		if (!exec_op(fd, &r))
			check("scale", s0, ref, n);
	}

	/* --- AXPY (gradient accumulation) ----------------------------------- */
	memcpy(s0, seed, n * sizeof(s32));
	memcpy(s1, grad, n * sizeof(s32));
	memcpy(ref, seed, n * sizeof(s32));
	zct_op_axpy(ref, grad, n, ZCT_FLOAT_TO_Q16(0.5));
	{
		struct zct_op_req r = { .op = ZCT_OP_AXPY, .dst_slot = 0,
					.src_slot = 1, .count = n,
					.arg0_q16 = ZCT_FLOAT_TO_Q16(0.5) };
		if (!exec_op(fd, &r))
			check("axpy", s0, ref, n);
	}

	/* --- fused SGD + momentum ------------------------------------------- */
	memcpy(s0, seed, n * sizeof(s32));
	memcpy(s1, grad, n * sizeof(s32));
	memset(s2, 0, n * sizeof(s32));
	memcpy(ref, seed, n * sizeof(s32));
	memset(mom_ref, 0, sizeof(mom_ref));
	zct_op_sgd(ref, grad, mom_ref, n, ZCT_FLOAT_TO_Q16(0.1),
		   ZCT_FLOAT_TO_Q16(0.9));
	{
		struct zct_op_req r = { .op = ZCT_OP_SGD, .dst_slot = 0,
					.src_slot = 1, .aux_slot = 2, .count = n,
					.arg0_q16 = ZCT_FLOAT_TO_Q16(0.1),
					.arg1_q16 = ZCT_FLOAT_TO_Q16(0.9) };
		if (!exec_op(fd, &r)) {
			check("sgd.weights", s0, ref, n);
			check("sgd.momentum", s2, mom_ref, n);
		}
	}

	/* --- BLEND (zero-copy adapter composition) -------------------------- */
	memcpy(s0, seed, n * sizeof(s32));
	memcpy(s1, grad, n * sizeof(s32));
	zct_op_blend(ref, seed, grad, n, ZCT_FLOAT_TO_Q16(0.3),
		     ZCT_FLOAT_TO_Q16(0.7));
	{
		struct zct_op_req r = { .op = ZCT_OP_BLEND, .dst_slot = 3,
					.src_slot = 0, .aux_slot = 1, .count = n,
					.arg0_q16 = ZCT_FLOAT_TO_Q16(0.3),
					.arg1_q16 = ZCT_FLOAT_TO_Q16(0.7) };
		if (!exec_op(fd, &r))
			check("blend", s3, ref, n);
	}

	/* --- L1 norm reduction ---------------------------------------------- */
	memcpy(s0, seed, n * sizeof(s32));
	{
		struct zct_op_req r = { .op = ZCT_OP_L1_NORM, .src_slot = 0,
					.count = n };
		s32 want = zct_op_l1_norm(seed, n);

		if (!exec_op(fd, &r)) {
			if ((s32)r.result == want) {
				printf("  ok   l1_norm (%lld)\n",
				       (long long)r.result);
			} else {
				printf("  FAIL l1_norm: got %lld want %d\n",
				       (long long)r.result, want);
				failures++;
			}
		}
	}

	/* --- adapter hot-swap ------------------------------------------------ */
	{
		__u32 slot = 2;

		if (ioctl(fd, ZCT_IOC_SET_ACTIVE, &slot)) {
			perror("  ioctl SET_ACTIVE");
			failures++;
		} else if (!ioctl(fd, ZCT_IOC_GET_LAYOUT, &lay) &&
			   lay.active_slot == 2) {
			printf("  ok   hot-swap active_slot=2\n");
		} else {
			printf("  FAIL hot-swap did not stick\n");
			failures++;
		}
	}

	/* --- rejection of out-of-range requests ------------------------------ */
	{
		struct zct_op_req r = { .op = ZCT_OP_SCALE,
					.dst_slot = (u32)lay.n_slots + 5,
					.count = n, .arg0_q16 = ZCT_Q16_ONE };
		if (ioctl(fd, ZCT_IOC_EXEC, &r) == 0) {
			printf("  FAIL bad slot was accepted\n");
			failures++;
		} else {
			printf("  ok   bad slot rejected\n");
		}

		r.dst_slot = 0;
		r.offset = lay.slot_elems - 1;
		r.count = 1024;
		if (ioctl(fd, ZCT_IOC_EXEC, &r) == 0) {
			printf("  FAIL out-of-range span was accepted\n");
			failures++;
		} else {
			printf("  ok   out-of-range span rejected\n");
		}
	}

	/* --- telemetry -------------------------------------------------------- */
	if (!ioctl(fd, ZCT_IOC_GET_STATS, &st)) {
		printf("stats: ops=%llu elems=%llu zero_copied=%llu bytes swaps=%llu\n",
		       (unsigned long long)st.ops_total,
		       (unsigned long long)st.elems_total,
		       (unsigned long long)st.bytes_zero_copied,
		       (unsigned long long)st.slot_switches);
		printf("see also: cat %s\n", ZCT_PROC_PATH);
	}

	munmap(base, lay.buf_size);
	close(fd);

	printf(failures ? "\nFAILED (%d)\n" : "\nPASS: kernel operated on the shared mapping in place\n",
	       failures);
	return failures ? 2 : 0;
}
