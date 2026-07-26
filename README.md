# Zero-Cost Kernel-Space Adapter Tuning

Fine-tune a small language model on **CPU and RAM only** — no paid GPU — using
**LoRA** adapters and the **GGUF** format, served with **Ollama**. A companion
**Linux kernel module** provides a **zero-copy, slotted tensor buffer** with
**in-kernel fixed-point operations** (gradient accumulation, fused SGD, adapter
blending, int8 quantization), plus HugePages tuning that is **measured, not
asserted**.

> **Honest scope.** You cannot literally train a neural network *inside* the
> Linux kernel — there is no DL runtime in kernel space, the FPU is not freely
> usable, and a module cannot intercept userspace BLAS matmul. So **training
> runs in userspace** (HF PEFT, CPU). The kernel's job is to **hold the tensors
> and adjust them in place without copying**. See
> [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full reality check.

## What's in the box

| Area | Path | What it does |
|------|------|--------------|
| Shared numerics | `kernel/zct_ops.h` | Q16.16 tensor kernels compiled into **both** the module and a userspace `.so` |
| Kernel module | `kernel/` | `/dev/zct_adapter`: zero-copy `mmap`, slot registry, opcode dispatcher, `/proc` telemetry |
| Userspace bridge | `userspace/` | `zct_shm.py`, `libzct_ops.so`, C harness, parity suite, TLB benchmark |
| Tuning | `tuning/` | CPU LoRA training, **adapter merging** (svd/ties/linear), **perplexity eval** |
| Convert | `convert/` | Wraps llama.cpp `convert_lora_to_gguf.py` → `adapter.gguf` |
| Runtime | `runtime/` | Ollama `Modelfile` (`FROM` base GGUF + `ADAPTER`) |
| Scripts | `scripts/` | HugePages setup, **TLB measurement**, model download, kernel build, full pipeline |

## Quickstart

```bash
# 0. (optional, real host) reserve HugePages
sudo scripts/setup_hugepages.sh 1024

# 1. install the CPU training stack
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r tuning/requirements.txt

# 2. build the userspace library + tools, and verify the numerics
make -C userspace && python3 userspace/test_parity.py

# 3. train LoRA adapters on CPU
python tuning/train_lora.py --use-zct-shm

# 4. convert to GGUF and serve
convert/convert_adapter.sh
scripts/download_model.sh
runtime/run_ollama.sh "Summarize the Zero-Cost pipeline in one sentence."
```

Whole pipeline end to end (each stage degrades gracefully):

```bash
scripts/run_all.sh              # full 1.5B pipeline
ZCT_SMOKE=1 scripts/run_all.sh  # fast smoke test (0.5B, few steps)
```

## The interesting parts

### One set of numerics, compiled twice

`kernel/zct_ops.h` is compiled into the kernel module **and** into
`userspace/libzct_ops.so`. The userspace fallback is therefore not a NumPy
re-implementation that can silently drift from the kernel — it is the same C.
`userspace/test_parity.py` proves it, fuzzing saturation edges and negative
rounding against an independent model:

```
$ python3 userspace/test_parity.py
320 checks passed, 0 failed
```

It also means the kernel's math is unit-testable **with no kernel and no root**.

### In-kernel tensor operations on shared pages

One `mmap`, divided into slots, with ops that name slots rather than addresses:

| Opcode | Effect |
|--------|--------|
| `AXPY` | `dst += src * α` — gradient accumulation, zero copy |
| `SGD` | `mom = μ·mom + grad; w -= lr·mom` — fused optimizer step |
| `BLEND` | `dst = a·wa + b·wb` — compose two resident adapters |
| `QUANTIZE_I8` / `DEQUANT_I8` | symmetric int8 round trip |
| `L1_NORM` | inspect adapter magnitude without copying it out |

Plus **adapter hot-swap**: several LoRA slabs stay resident in different slots;
switching costs one ioctl. Telemetry at `/proc/zct_adapter`.

### HugePages, measured

`scripts/measure_tlb.sh` runs a dependent pointer chase and **refuses to report
a number when the kernel did not actually hand out huge pages** — which is what
happens inside most containers:

```
  4 KiB pages              169.01 ns/access   THP-backed=0/524288 KiB
  2 MiB THP                155.82 ns/access   THP-backed=0/524288 KiB
  2 MiB HugeTLB            109.44 ns/access   THP-backed=524288/524288 KiB

  THP     : INCONCLUSIVE -- kernel did not promote the range
  HugeTLB : 1.54x vs 4 KiB  (524288 KiB at 2 MiB page size)
```

### Adapter composition

```bash
# exact: merges the true weight deltas, refactorizes with truncated SVD
python tuning/merge_adapters.py out/lora-a out/lora-b --method svd

# interference-aware sign election across three adapters
python tuning/merge_adapters.py out/a out/b out/c --method ties --density 0.2

# cheap linear blend, routed through the zero-copy kernel BLEND op
python tuning/merge_adapters.py out/a out/b --method linear --use-zct-shm
```

Then check whether it actually helped, on held-out data:

```bash
python tuning/eval_adapter.py --adapter out/lora-a out/lora-merged
```

## The kernel module (real host only)

```bash
sudo apt-get install linux-headers-$(uname -r) build-essential
sudo scripts/build_kernel_module.sh    # build + load + C/Python self-tests
cat /proc/zct_adapter
```

Without the module, `zct_shm.py` reports `backend: fallback` and runs the same
math through `libzct_ops.so`, so every other part of the pipeline works
anywhere. See [docs/KERNEL_MODULE.md](docs/KERNEL_MODULE.md).

## Requirements

- Linux x86-64, Python 3.10+, `gcc`/`make`
- ~4 GB RAM free for the 1.5B model in fp32 (0.5B fallback for less)
- [Ollama](https://ollama.com) for serving; `git` or `curl` for the converter
- Kernel headers + root **only** for the optional kernel module

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — how it fits together + honest limits
- [docs/KERNEL_MODULE.md](docs/KERNEL_MODULE.md) — LKM design, opcodes, build, safety
- [docs/HUGEPAGES.md](docs/HUGEPAGES.md) — memory-layout tuning and how to measure it

## License

MIT — see [LICENSE](LICENSE).
