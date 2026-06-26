# Zero-Cost Kernel-Space Adapter Tuning

Fine-tune a small language model on **CPU and RAM only** — no paid GPU — using
**LoRA** adapters and the **GGUF** format, served with **Ollama**. A companion
**Linux kernel module** provides a **zero-copy `mmap` shared buffer** (HugePage
aware) so adapter/tensor adjustments can be routed through kernel-managed memory
to cut copy overhead.

> **Honest scope.** You cannot literally train a neural network *inside* the
> Linux kernel — there is no PyTorch in kernel space, the FPU is not freely
> usable in kernel context, and a module cannot intercept userspace BLAS matmul.
> So **training runs in userspace** (HF PEFT, CPU). The *kernel* contribution is
> a real, loadable character device that demonstrates **zero-copy memory sharing
> and an in-kernel, in-place tensor adjustment** on that shared buffer. See
> [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full reality check.

## What's in the box

| Area | Path | What it does |
|------|------|--------------|
| Kernel module | `kernel/` | `/dev/zct_adapter` char device: zero-copy `mmap` buffer + `ioctl` fixed-point tensor scale |
| Userspace bridge | `userspace/` | `zct_shm.py` (device **or** anonymous `mmap`+`MADV_HUGEPAGE` fallback), C test harness, copy micro-benchmark |
| Tuning | `tuning/` | CPU LoRA training (`train_lora.py`) with HF PEFT, batch 1 + grad accumulation |
| Convert | `convert/` | Wraps llama.cpp `convert_lora_to_gguf.py` → `adapter.gguf` |
| Runtime | `runtime/` | Ollama `Modelfile` (`FROM` base GGUF + `ADAPTER`) and run script |
| Scripts | `scripts/` | HugePages setup, model download, kernel build, full pipeline |

## Quickstart

```bash
# 0. (optional, real host) enable HugePages to reduce TLB misses
sudo scripts/setup_hugepages.sh 1024

# 1. install the CPU training stack
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r tuning/requirements.txt

# 2. train LoRA adapters on CPU (small sample dataset)
python tuning/train_lora.py --use-zct-shm

# 3. convert the PEFT adapter to GGUF
convert/convert_adapter.sh

# 4. download the base GGUF model (Q4_K_M)
scripts/download_model.sh

# 5. serve + query with Ollama
runtime/run_ollama.sh "Summarize the Zero-Cost pipeline in one sentence."
```

Or run the whole thing end-to-end (best-effort, each stage degrades gracefully):

```bash
scripts/run_all.sh              # full pipeline
ZCT_SMOKE=1 scripts/run_all.sh  # fast smoke test (0.5B model, few steps)
```

## The kernel module (real host only)

The module needs your running kernel's headers and root, so it builds/loads on a
real Linux machine (not inside a headerless container):

```bash
sudo apt-get install linux-headers-$(uname -r) build-essential   # Debian/Ubuntu
sudo scripts/build_kernel_module.sh        # build + load + C/Python self-tests
```

When loaded, `userspace/zct_shm.py` reports `backend: kernel` and performs the
scale **inside the kernel** on the mmap'd pages. When **not** loaded, the same
API runs on an anonymous `MADV_HUGEPAGE` mapping with identical math — so every
other part of the pipeline works anywhere. See
[docs/KERNEL_MODULE.md](docs/KERNEL_MODULE.md).

## Requirements

- Linux x86-64, Python 3.10+, `gcc`/`make`/`cmake`
- ~4 GB RAM free for the 1.5B model in fp32 (use the 0.5B fallback for less)
- [Ollama](https://ollama.com) for serving; `git` for the llama.cpp converter
- Kernel headers + root **only** for the optional kernel module

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — how the pieces fit + honest limits
- [docs/KERNEL_MODULE.md](docs/KERNEL_MODULE.md) — LKM design, build, load, safety
- [docs/HUGEPAGES.md](docs/HUGEPAGES.md) — memory-layout tuning

## License

MIT — see [LICENSE](LICENSE).
