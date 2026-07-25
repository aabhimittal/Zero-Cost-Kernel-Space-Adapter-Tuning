# Userspace build: the shared op library and the device test harness.
#
#   make            # build libzct_ops.so and test_device
#   make test       # build, then run the parity test suite (no kernel needed)
#   make clean
#
# libzct_ops.so compiles ../kernel/zct_ops.h for userspace, so the Python
# fallback executes the same code the kernel module does.

CC      ?= cc
KDIR    := ../kernel
CFLAGS  := -Wall -Wextra -O2 -I$(KDIR)
LDFLAGS :=

all: libzct_ops.so test_device bench_tlb

libzct_ops.so: libzct_ops.c $(KDIR)/zct_ops.h
	$(CC) $(CFLAGS) -shared -fPIC -fvisibility=hidden -o $@ libzct_ops.c

# The device harness only runs if the kernel module is loaded, but it always
# compiles -- which keeps the ABI header honest on machines without headers.
test_device: test_device.c $(KDIR)/zct_adapter.h $(KDIR)/zct_ops.h
	$(CC) $(CFLAGS) -o $@ test_device.c

# Empirically measures the TLB benefit of huge pages (see docs/HUGEPAGES.md).
bench_tlb: bench_tlb.c
	$(CC) $(CFLAGS) -o $@ bench_tlb.c

test: libzct_ops.so
	python3 test_parity.py

clean:
	rm -f libzct_ops.so test_device bench_tlb

.PHONY: all test clean
