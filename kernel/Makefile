# Kbuild Makefile for the zct_adapter out-of-tree kernel module.
#
# Usage:
#   make            # build zct_adapter.ko against the running kernel
#   make clean      # remove build artifacts
#   sudo make load  # insmod + create the device node (see build_kernel_module.sh)
#   sudo make unload
#
# Requires kernel headers for your running kernel:
#   Debian/Ubuntu : sudo apt-get install linux-headers-$(uname -r)
#   Fedora/RHEL   : sudo dnf install kernel-devel-$(uname -r)

obj-m += zct_adapter.o

KDIR ?= /lib/modules/$(shell uname -r)/build
PWD  := $(shell pwd)

all:
	$(MAKE) -C $(KDIR) M=$(PWD) modules

clean:
	$(MAKE) -C $(KDIR) M=$(PWD) clean

load: all
	sudo insmod zct_adapter.ko
	@echo "Loaded. Device: /dev/zct_adapter (created automatically by misc subsystem)."

unload:
	sudo rmmod zct_adapter

.PHONY: all clean load unload
