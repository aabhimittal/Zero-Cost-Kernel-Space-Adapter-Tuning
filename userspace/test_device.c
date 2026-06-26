// SPDX-License-Identifier: GPL-2.0
/*
 * test_device.c - C harness exercising /dev/zct_adapter end-to-end.
 *
 * Build:  cc -Wall -O2 -I../kernel -o test_device test_device.c
 * Run  :  ./test_device           (requires the module loaded on the host)
 *
 * It mmaps the kernel buffer (zero copy), writes a known Q16.16 ramp, asks the
 * kernel to scale it by 2x in place, and verifies the result through the SAME
 * mapping -- proving the kernel transformed the very pages userspace holds.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/ioctl.h>

#include "zct_adapter.h"

int main(void)
{
	int fd = open(ZCT_DEVICE_PATH, O_RDWR);
	if (fd < 0) {
		perror("open " ZCT_DEVICE_PATH);
		fprintf(stderr, "Is the module loaded?  sudo insmod zct_adapter.ko\n");
		return 1;
	}

	struct zct_info info;
	if (ioctl(fd, ZCT_IOC_GET_INFO, &info)) {
		perror("ioctl GET_INFO");
		return 1;
	}
	printf("buf_size=%llu page_size=%llu apply_count=%llu\n",
	       (unsigned long long)info.buf_size,
	       (unsigned long long)info.page_size,
	       (unsigned long long)info.apply_count);

	int32_t *buf = mmap(NULL, info.buf_size, PROT_READ | PROT_WRITE,
			    MAP_SHARED, fd, 0);
	if (buf == MAP_FAILED) {
		perror("mmap");
		return 1;
	}

	/* Write 0,1,2,...,7 as Q16.16 values. */
	const int n = 8;
	for (int i = 0; i < n; i++)
		buf[i] = i * ZCT_Q16_ONE;

	struct zct_scale_req req = {
		.offset = 0,
		.count = n,
		.dtype = ZCT_DTYPE_S32,
		.scale_q16 = ZCT_FLOAT_TO_Q16(2.0),
	};
	if (ioctl(fd, ZCT_IOC_APPLY_SCALE, &req)) {
		perror("ioctl APPLY_SCALE");
		return 1;
	}

	int ok = 1;
	for (int i = 0; i < n; i++) {
		double v = (double)buf[i] / ZCT_Q16_ONE;
		printf("buf[%d] = %.3f\n", i, v);
		if (v != 2.0 * i)
			ok = 0;
	}

	munmap(buf, info.buf_size);
	close(fd);
	printf(ok ? "PASS: kernel scaled the shared buffer in place\n"
		  : "FAIL: unexpected values\n");
	return ok ? 0 : 2;
}
