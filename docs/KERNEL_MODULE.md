# The `zct_adapter` Kernel Module

A small, readable Loadable Kernel Module (LKM) that exposes a **zero-copy shared
buffer** and an **in-kernel tensor adjustment**. It is the "kernel-space" half of
the project.

## What it provides

- A misc character device at **`/dev/zct_adapter`**.
- A page-aligned buffer (default **2 MiB**, huge-page sized) allocated with
  `vmalloc_user()`.
- **`mmap`** support via `remap_vmalloc_range()` — userspace maps the *same
  physical pages* the kernel holds, so there is no copy on the data path.
- **`ioctl`** commands (ABI in [`kernel/zct_adapter.h`](../kernel/zct_adapter.h)):
  - `ZCT_IOC_GET_INFO` — buffer size, page size, op counter.
  - `ZCT_IOC_APPLY_SCALE` — multiply a `[offset, count)` region in place by a
    **Q16.16 fixed-point** factor (`dtype` = `s32` or `u8`). This is the
    kernel-side "tensor adjustment."
  - `ZCT_IOC_ZERO` — zero the buffer.

## Why these design choices

| Choice | Reason |
|--------|--------|
| `vmalloc_user` + `remap_vmalloc_range` | Simple, safe zero-copy mmap of a sizeable buffer without needing physically contiguous memory |
| Q16.16 integer math | Kernel FPU isn't freely usable; fixed-point avoids `kernel_fpu_begin/end` |
| 2 MiB default size | Aligns with x86-64 huge pages → TLB-friendly mapping |
| `miscdevice` | Auto-creates the device node; no manual `mknod`/major number juggling |
| `mutex` around transforms | Serializes concurrent `APPLY_SCALE` callers |

## Build & load (real Linux host)

Requires kernel headers for the running kernel and root. **It will not build in a
container without `/lib/modules/$(uname -r)/build`.**

```bash
# Debian/Ubuntu
sudo apt-get install linux-headers-$(uname -r) build-essential
# Fedora/RHEL
sudo dnf install kernel-devel-$(uname -r) gcc make

# one-shot: build + load + run C and Python self-tests
sudo scripts/build_kernel_module.sh

# or manually
cd kernel
make
sudo insmod zct_adapter.ko          # optional: buf_size=4194304
dmesg | tail                        # "zct_adapter: loaded ..."
sudo rmmod zct_adapter              # unload
```

Load-time parameter: `insmod zct_adapter.ko buf_size=<bytes>` (rounded up to a
page).

## Verify

```bash
# C harness: writes a ramp, asks the kernel to 2x it, checks via the mmap
cc -Wall -O2 -Ikernel -o userspace/test_device userspace/test_device.c
sudo ./userspace/test_device          # expects PASS

# Python bridge: should print "backend: kernel"
sudo python3 userspace/zct_shm.py
```

## Safety notes

- Out-of-tree, GPL-licensed, builds against your exact running kernel — do not
  load a `.ko` built for a different kernel version.
- The device mode is `0666` for easy demos; tighten to `0600` + a udev rule for
  anything beyond experimentation.
- This is educational code: no DMA, no hardware access, just a shared buffer and
  an integer transform. It cannot and does not run model training.

## Mapping to the project brief

The brief asks to "route tensor adjustments through memory-mapped, zero-copy
kernel operations." That is exactly the `mmap` + `APPLY_SCALE` path here: a
userspace trainer stages adapter tensors into the shared buffer and the kernel
adjusts them in place, with no copy across the syscall boundary. The training
itself stays in userspace (see [ARCHITECTURE.md](ARCHITECTURE.md)).
