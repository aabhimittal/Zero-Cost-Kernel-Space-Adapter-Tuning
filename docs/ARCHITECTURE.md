# Architecture

## Goal

Produce a tuned small LLM at **zero GPU cost** and demonstrate a **kernel-space
memory path** for the tensor data involved. The system has three layers:

```
                    ┌───────────────────────────────────────────────┐
   userspace        │  tuning/train_lora.py  (HF PEFT, CPU, batch=1) │
   (training +      │        │  saves LoRA adapter                   │
    serving)        │        ▼                                       │
                    │  convert/convert_adapter.sh → adapter.gguf     │
                    │        │                                       │
                    │        ▼                                       │
                    │  runtime/Modelfile (Ollama: FROM + ADAPTER)    │
                    └───────────────┬───────────────────────────────┘
                                    │ optional staging (zero copy)
   bridge           ┌───────────────▼───────────────────────────────┐
                    │  userspace/zct_shm.py                          │
                    │   • /dev/zct_adapter mmap  (backend=kernel)    │
                    │   • OR anon mmap + MADV_HUGEPAGE (fallback)    │
                    └───────────────┬───────────────────────────────┘
                                    │ same physical pages (no copy)
   kernel           ┌───────────────▼───────────────────────────────┐
                    │  kernel/zct_adapter.ko                         │
                    │   • vmalloc_user buffer, remap_vmalloc_range   │
                    │   • ioctl APPLY_SCALE: in-place Q16.16 adjust  │
                    └───────────────────────────────────────────────┘
```

## Data flow

1. **Train** LoRA adapters on CPU from `tuning/data/instructions.jsonl`. Only the
   low-rank adapter matrices are trainable, so memory stays small; batch size 1 +
   gradient accumulation keeps the peak footprint within commodity RAM.
2. **Stage (optional)** the trained adapter deltas into the shared buffer via
   `zct_shm`. If the kernel module is loaded, the pages userspace writes *are* the
   kernel's pages, and `ioctl(ZCT_IOC_APPLY_SCALE)` rescales them in place — a
   tensor adjustment executed in the kernel with no syscall-boundary copy.
3. **Convert** the PEFT adapter to a GGUF adapter using llama.cpp's upstream
   `convert_lora_to_gguf.py`.
4. **Serve** with Ollama: the `Modelfile` loads the base GGUF (`FROM`) and
   attaches the LoRA (`ADAPTER`).

## Honest reality check

The original brief describes "fine-tuning directly within the OS kernel's memory
space" and "intercepting matrix multiplication via an LKM." Those phrasings are
not literally implementable, and this project does not pretend otherwise:

| Claim in brief | Reality | What we actually do |
|----------------|---------|---------------------|
| Train the model inside the kernel | Not possible — no DL runtime in kernel, FPU restricted (`kernel_fpu_begin/end` only), no userspace libs | Train in userspace with PEFT on CPU |
| LKM intercepts matrix multiply | A module can't hook userspace BLAS calls | Provide a zero-copy buffer + an in-kernel *integer* (Q16.16) in-place scale to demonstrate kernel-side tensor ops |
| Zero-copy kernel operations | Real and useful | `mmap` of a `vmalloc_user` buffer via `remap_vmalloc_range`; userspace and kernel share the same pages |
| HugePages reduce TLB misses | Real | `scripts/setup_hugepages.sh` + `MADV_HUGEPAGE` in the bridge |

### Why fixed-point in the kernel?

Floating-point is not freely usable in kernel context. Rather than wrap every op
in `kernel_fpu_begin()/end()` (heavy, error-prone), the in-kernel transform uses
**Q16.16 fixed-point** integer math. The userspace fallback mirrors that exact
math so results are identical whether or not the module is loaded.

## Where the "zero cost" comes from

- **No GPU**: all compute is CPU/RAM via PyTorch CPU + llama.cpp/Ollama.
- **LoRA**: train a few million adapter params instead of billions.
- **GGUF Q4_K_M**: 4-bit base weights keep RAM and disk small.
- **HugePages + zero-copy**: reduce memory-management overhead on the hot path.
