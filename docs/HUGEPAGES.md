# HugePages & Memory Layout Tuning

Memory-bound CPU training and inference spend real time in address translation.
HugePages reduce that overhead.

## Why it helps

The CPU caches virtual→physical translations in the **TLB**. With the standard
4 KiB page size, a multi-GB model needs millions of translations, so the TLB
thrashes (a **TLB miss** triggers a slow page-table walk). A **HugePage** maps
**2 MiB** (or 1 GiB) at once, so one TLB entry covers 512× more memory — fewer
misses, less walking, better throughput on tensor-heavy, memory-bound workloads.

## Two flavors

| Type | What | How |
|------|------|-----|
| **Static HugePages** | Pre-reserved pool of huge pages | `vm.nr_hugepages` sysctl |
| **Transparent HugePages (THP)** | Kernel promotes regular pages to huge ones automatically | `/sys/kernel/mm/transparent_hugepage/enabled` |

This project uses both ideas:
- `scripts/setup_hugepages.sh` reserves a static pool and sets THP to `madvise`.
- `userspace/zct_shm.py` calls `madvise(MADV_HUGEPAGE)` on its fallback mapping,
  so the buffer is THP-backed even without the kernel module.

## Usage

```bash
# reserve 1024 huge pages (= 2 GiB at 2 MiB each); needs root
sudo scripts/setup_hugepages.sh 1024

# or directly, as the brief shows:
echo 1024 | sudo tee /proc/sys/vm/nr_hugepages
```

Check the result:

```bash
grep -i huge /proc/meminfo
#   HugePages_Total:    1024
#   HugePages_Free:     1024
#   Hugepagesize:       2048 kB
```

Make it persistent across reboots — add to `/etc/sysctl.conf`:

```
vm.nr_hugepages = 1024
```

## Caveats

- **Containers** often expose `/proc/sys/vm/nr_hugepages` read-only; the setup
  script detects this, warns, and continues. Run it on the host for real effect.
- Static HugePages are reserved up front and unavailable to normal allocations,
  so size the pool to what you actually need.
- THP can add latency from background compaction; `madvise` mode (set by the
  script) limits promotion to memory that explicitly opts in via `MADV_HUGEPAGE`,
  which is what the bridge requests.

## Verifying the effect

`userspace/bench_copy.py` contrasts a copy-heavy update path with an in-place
zero-copy update on the shared (THP-backed) buffer. With HugePages enabled and
the kernel module loaded, the in-place path avoids both the extra allocation and
the syscall-boundary copy.
