# HugePages & Memory Layout Tuning

Memory-bound CPU training spends real time in address translation. HugePages
reduce that. This page explains the mechanism and, more usefully, shows how to
**measure it on your own machine** instead of taking the claim on faith.

## Why it helps

The CPU caches virtual→physical translations in the **TLB**. A typical x86-64
core has roughly 1500–2000 L2 dTLB entries:

| Page size | Entries | Memory the TLB can cover |
|-----------|---------|--------------------------|
| 4 KiB | ~1536 | ~6 MiB |
| 2 MiB | ~1536 | ~3 GiB |

A multi-hundred-MB working set therefore thrashes the TLB with 4 KiB pages and
fits comfortably with 2 MiB pages. Each miss costs a page-table walk.

## Two different mechanisms

They are frequently conflated, and they fail in different ways:

| | **Static HugeTLB** | **Transparent HugePages (THP)** |
|---|---|---|
| Enabled by | `vm.nr_hugepages` | `/sys/kernel/mm/transparent_hugepage/enabled` |
| Requested by | `mmap(MAP_HUGETLB)` | `madvise(MADV_HUGEPAGE)` |
| Guarantee | reserved up front; allocation **fails loudly** if the pool is short | best-effort; the kernel may **silently decline** |
| Shows up in | `KernelPageSize: 2048 kB` in `/proc/self/smaps` | `AnonHugePages:` in smaps |

The silent-decline behaviour of THP is why the benchmark below checks whether it
actually got huge pages before reporting any number.

## Measure it

```bash
sudo scripts/measure_tlb.sh            # 512 MiB working set, 5 passes
sudo scripts/measure_tlb.sh 1024 5     # larger working set
```

This builds and runs `userspace/bench_tlb.c`, which does a **dependent pointer
chase** over a randomly permuted cycle of pages. Each access lands on a new page
and its address depends on the value just loaded, so the prefetcher cannot hide
the latency — the measurement isolates translation cost.

Measured in this project's own container (4 vCPU, 15 GiB):

```
  4 KiB pages              169.01 ns/access   THP-backed=0/524288 KiB
  2 MiB THP                155.82 ns/access   THP-backed=0/524288 KiB
  2 MiB HugeTLB            109.44 ns/access   THP-backed=524288/524288 KiB

  THP     : INCONCLUSIVE -- kernel did not promote the range
  HugeTLB : 1.54x vs 4 KiB  (524288 KiB at 2 MiB page size)
```

Two things worth reading off that output:

1. **HugeTLB delivered a real 1.54x** on the worst case for the TLB, verified by
   `KernelPageSize: 2048 kB` on the mapping.
2. **THP silently did nothing** in this container — and the harness says so
   rather than reporting the meaningless 1.02x difference as a result. If a
   benchmark cannot show that it got huge pages, its "speedup" is noise.

Real training sees a smaller but same-signed effect, since it is not purely
translation-bound.

## Configure

```bash
# reserve 1024 huge pages (= 2 GiB at 2 MiB each)
sudo scripts/setup_hugepages.sh 1024

# or directly, as the project brief shows
echo 1024 | sudo tee /proc/sys/vm/nr_hugepages
```

Check:

```bash
grep -i huge /proc/meminfo
#   HugePages_Total:    1024
#   HugePages_Free:     1024
#   Hugepagesize:       2048 kB
```

Persist across reboots via `/etc/sysctl.conf`:

```
vm.nr_hugepages = 1024
```

## How the project uses this

- `scripts/setup_hugepages.sh` reserves the static pool and sets THP to
  `madvise`.
- `userspace/zct_shm.py` calls `madvise(MADV_HUGEPAGE)` on its fallback mapping.
- The kernel module sizes its buffer and slots to whole pages, defaulting to
  8 MiB in 2 MiB slots so the mapping is huge-page aligned.

## Caveats

- **Containers and VMs** frequently expose `/proc/sys/vm/nr_hugepages` read-only
  or disable THP entirely. `setup_hugepages.sh` detects this, warns, and
  continues.
- Static HugePages are reserved up front and unavailable to normal allocations —
  size the pool to what you need.
- THP `always` can add latency from background compaction; `madvise` limits
  promotion to memory that opts in, which is what the bridge requests.
