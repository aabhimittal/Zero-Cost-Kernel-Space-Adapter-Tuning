# The `zct_adapter` Kernel Module

A small, readable Loadable Kernel Module that provides a **zero-copy slotted
tensor buffer** and a set of **in-kernel fixed-point tensor operations**. It is
the "kernel-space" half of the project.

## What it provides

- A misc character device at **`/dev/zct_adapter`**.
- A page-aligned buffer (default **8 MiB**) allocated with `vmalloc_user()` and
  carved into **N equal slots** (default 4).
- **`mmap`** via `remap_vmalloc_range()` — userspace maps the *same physical
  pages* the kernel holds, so there is no copy on the data path.
- **`ZCT_IOC_EXEC`**, a single unified opcode dispatcher (see below).
- **Adapter hot-swap** (`ZCT_IOC_SET_ACTIVE`): several LoRA slabs stay resident
  in different slots; switching the active one is one ioctl, no reload.
- **Telemetry** at `/proc/zct_adapter` and via `ZCT_IOC_GET_STATS`.

## The slot model

```
+-----------+-----------+-----------+-----------+
|  slot 0   |  slot 1   |  slot 2   |  slot 3   |   <- one mmap, no copies
+-----------+-----------+-----------+-----------+
  weights     gradient    momentum    adapter B
```

Slots let a whole workflow live inside one mapping. Operations name slots, not
addresses, so the data never moves.

## Operations

All arithmetic is **Q16.16 signed fixed point** with 64-bit intermediates,
rounding half away from zero and saturating on overflow.

| Opcode | Effect | Why it exists |
|--------|--------|---------------|
| `SCALE` | `dst *= a0` | the basic in-place tensor adjustment |
| `AXPY` | `dst += src * a0` | **gradient accumulation** as a zero-copy kernel op |
| `SGD` | `mom = a1*mom + grad; w -= a0*mom` | fused optimizer step over three slots |
| `BLEND` | `dst = src*a0 + aux*a1` | **zero-copy adapter composition** |
| `QUANTIZE_I8` | `dst = clamp(round(src*a0), ±127)` | symmetric int8 quantization |
| `DEQUANT_I8` | `dst = src * a0` | the inverse |
| `L1_NORM` | `result = sum(|src|)` | inspect adapter magnitude without copying it out |

Adding an operation costs an enum value, not a new ioctl number.

## Why fixed point, not floating point

Floating point is not freely usable in kernel context — it requires
`kernel_fpu_begin()`/`kernel_fpu_end()` around every operation, which is
expensive and easy to get wrong. Q16.16 integer math gives deterministic,
portable results with no FPU involvement at all.

## The parity guarantee

The numerics live in [`kernel/zct_ops.h`](../kernel/zct_ops.h), which is compiled
into **both**:

1. the kernel module, and
2. `userspace/libzct_ops.so` (via `userspace/libzct_ops.c`).

So the userspace fallback is not a re-implementation that can drift — it is the
same source compiled twice. `userspace/test_parity.py` verifies this against an
independent Python model of the semantics, fuzzing saturation edges
(`INT32_MIN/MAX`), negative operands (where round-half-away-from-zero differs
from a plain `>>`), and zero:

```bash
make -C userspace && python3 userspace/test_parity.py
# 320 checks passed, 0 failed
```

When the module is loaded, the same suite additionally runs identical vectors
through the kernel and the library and requires them to agree element-by-element.

This also makes the kernel's math **unit-testable with no kernel and no root** —
the out-of-tree analogue of an in-tree KUnit host test.

## Build & load (real Linux host)

Requires kernel headers for the running kernel and root.

```bash
# Debian/Ubuntu
sudo apt-get install linux-headers-$(uname -r) build-essential
# Fedora/RHEL
sudo dnf install kernel-devel-$(uname -r) gcc make

# one-shot: build + load + run the C and Python self-tests
sudo scripts/build_kernel_module.sh

# or manually
make -C kernel                      # -> zct_adapter.ko
sudo insmod kernel/zct_adapter.ko   # optional: buf_size=16777216 n_slots=8
dmesg | tail
cat /proc/zct_adapter
sudo rmmod zct_adapter
```

To compile against headers other than the running kernel's (useful for CI, and
how this repo's module was verified):

```bash
make -C kernel KDIR=/lib/modules/6.11.0-17-generic/build
```

A module built for one kernel version will not *load* on another — the
`vermagic` must match — but it will compile, which catches real errors.

## Verify

```bash
# C harness: exercises every opcode, hot-swap, bounds rejection, and telemetry,
# cross-checking each result against zct_ops.h compiled into the test binary
make -C userspace test_device
sudo ./userspace/test_device

# Python bridge: should report backend "kernel"
sudo python3 userspace/zct_shm.py

# telemetry
cat /proc/zct_adapter
```

## Safety notes

- Out-of-tree, GPL, built against your exact running kernel.
- Every `EXEC` request is bounds-checked against the slot geometry with
  overflow-safe arithmetic; the C harness asserts that bad slots and
  out-of-range spans are rejected.
- A mutex serialises all mutating operations.
- The device mode is `0666` for easy demos — tighten to `0600` plus a udev rule
  for anything beyond experimentation.
- It is educational code: no DMA, no hardware access. It cannot and does not run
  model training.

## Mapping to the project brief

The brief asks to route "tensor adjustments and gradient accumulations through
memory-mapped, zero-copy kernel operations." That is exactly the `mmap` + `AXPY`
+ `SGD` path: a userspace trainer stages tensors into the shared mapping and the
kernel accumulates and updates them in place, with no copy across the syscall
boundary. Training itself stays in userspace — see
[ARCHITECTURE.md](ARCHITECTURE.md) for why that boundary is where it is.
