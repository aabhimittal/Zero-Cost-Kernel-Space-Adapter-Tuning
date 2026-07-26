# Architecture

## Goal

Produce a tuned small LLM at **zero GPU cost**, and demonstrate a genuine
**kernel-space memory path** for the tensor data involved.

```
                    ┌───────────────────────────────────────────────┐
   userspace        │  tuning/train_lora.py   (HF PEFT, CPU, bs=1)   │
   (training,       │  tuning/merge_adapters.py  (svd / ties / lin)  │
    merging,        │  tuning/eval_adapter.py    (held-out ppl)      │
    serving)        │        │  LoRA adapter                        │
                    │        ▼                                       │
                    │  convert/convert_adapter.sh -> adapter.gguf    │
                    │        ▼                                       │
                    │  runtime/Modelfile (Ollama: FROM + ADAPTER)    │
                    └───────────────┬───────────────────────────────┘
                                    │ stage tensors (no copy)
   bridge           ┌───────────────▼───────────────────────────────┐
                    │  userspace/zct_shm.py                          │
                    │   • /dev/zct_adapter mmap      -> "kernel"     │
                    │   • anon mmap + MADV_HUGEPAGE  -> "fallback"   │
                    │     ops via libzct_ops.so (same C as kernel)   │
                    └───────────────┬───────────────────────────────┘
                                    │ same physical pages
   kernel           ┌───────────────▼───────────────────────────────┐
                    │  kernel/zct_adapter.ko                         │
                    │   • vmalloc_user buffer, N slots               │
                    │   • remap_vmalloc_range  (zero-copy mmap)      │
                    │   • ZCT_IOC_EXEC: scale/axpy/sgd/blend/        │
                    │     quantize/dequant/l1_norm  (Q16.16)         │
                    │   • hot-swap active slot, /proc telemetry      │
                    └───────────────────────────────────────────────┘

   shared numerics: kernel/zct_ops.h  ──compiled into both────────────┘
```

## Data flow

1. **Train** LoRA adapters on CPU. Only low-rank matrices are trainable; batch
   size 1 plus gradient accumulation keeps the peak footprint small.
2. **Stage (optional)** tensors into the shared buffer's slots. If the module is
   loaded, the pages userspace writes *are* the kernel's pages, and `ZCT_IOC_EXEC`
   accumulates gradients (`AXPY`), applies a fused `SGD` step, or blends two
   resident adapters (`BLEND`) in place — no syscall-boundary copy.
3. **Merge (optional)** several adapters into one — `svd` composes the true
   weight deltas exactly, `ties` resolves sign conflicts, `linear` is the cheap
   approximation.
4. **Evaluate** held-out perplexity, base vs adapted, scoring completion tokens
   only.
5. **Convert** to a GGUF adapter with llama.cpp's upstream converter.
6. **Serve** with Ollama: `FROM` the base GGUF, `ADAPTER` the LoRA.

## The parity guarantee

The numeric kernels live in one dependency-free header,
[`kernel/zct_ops.h`](../kernel/zct_ops.h), compiled into **both** the module and
`userspace/libzct_ops.so`. The "fallback" path is therefore not an approximation
of the kernel's behaviour — it is the same source compiled twice.

Two consequences:

- **No drift.** A change to the rounding or saturation rules applies to both
  sides at once. `userspace/test_parity.py` fuzzes saturation edges and negative
  operands against an independent Python model, and additionally compares the
  kernel against the library element-by-element when the module is loaded.
- **Testable without a kernel.** The math is unit-testable on any machine with a
  C compiler, no root and no headers required — the out-of-tree analogue of an
  in-tree KUnit host test.

## Honest reality check

The original brief describes "fine-tuning directly within the OS kernel's memory
space" and "intercepting matrix multiplication via an LKM." Those are not
literally implementable, and this project does not pretend otherwise:

| Claim in brief | Reality | What this project does |
|----------------|---------|------------------------|
| Train the model inside the kernel | Impossible — no DL runtime in kernel space, FPU restricted to `kernel_fpu_begin/end` regions | Train in userspace with PEFT on CPU |
| LKM intercepts matrix multiply | A module cannot hook userspace BLAS calls | Provide real in-kernel tensor ops (`AXPY`, `SGD`, `BLEND`, quantize) on a shared buffer |
| Gradient accumulation via zero-copy kernel ops | **Achievable** | `ZCT_OP_AXPY` accumulates into a resident slot in place |
| Zero-copy kernel operations | **Achievable** | `remap_vmalloc_range` — userspace and kernel share pages |
| HugePages reduce TLB misses | **Achievable and measured** | 1.54x on a dependent page chase; see [HUGEPAGES.md](HUGEPAGES.md) |

### Why the boundary sits where it does

Backpropagation needs autograd, dynamic allocation, and floating-point matmul.
The kernel has none of those, and its FPU is off-limits without explicit
`kernel_fpu_begin()`/`kernel_fpu_end()` bracketing. So the split is: **userspace
decides what the numbers should be; the kernel moves and adjusts them without
copying.** That is the honest and useful version of the brief's intent.

## Where the "zero cost" comes from

- **No GPU** — all compute is CPU/RAM via PyTorch CPU and llama.cpp/Ollama.
- **LoRA** — train a few million adapter parameters instead of billions.
- **GGUF Q4_K_M** — 4-bit base weights keep RAM and disk small.
- **HugePages + zero-copy** — measurably less overhead on the memory hot path.
