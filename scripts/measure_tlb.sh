#!/usr/bin/env bash
# measure_tlb.sh - empirically measure what huge pages buy on THIS machine.
#
# The project asserts that HugePages reduce TLB misses. This script measures it,
# and refuses to report a number when the kernel did not actually hand out huge
# pages (which is common inside VMs and containers).
#
# Usage:
#   sudo ./measure_tlb.sh [SIZE_MIB] [PASSES] [NR_HUGEPAGES]
#
# Defaults: 512 MiB working set, 5 passes, reserve 512 huge pages (1 GiB).
# Root is only needed to grow the vm.nr_hugepages pool; the benchmark itself
# runs fine unprivileged against whatever pool already exists.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USR="$HERE/../userspace"
SIZE_MIB="${1:-512}"
PASSES="${2:-5}"
WANT_PAGES="${3:-0}"

# The pool must hold the whole working set, plus slack, or MAP_HUGETLB fails.
if [[ "$WANT_PAGES" == "0" ]]; then
  WANT_PAGES=$(( SIZE_MIB / 2 + 64 ))
fi

echo "=== huge page pool: before ==="
grep -iE 'HugePages_Total|HugePages_Free|Hugepagesize' /proc/meminfo || true
echo "THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo unavailable)"

echo
echo "=== reserving $WANT_PAGES huge pages (best-effort) ==="
if echo "$WANT_PAGES" > /proc/sys/vm/nr_hugepages 2>/dev/null; then
  echo "OK: vm.nr_hugepages=$WANT_PAGES"
else
  echo "WARN: cannot write vm.nr_hugepages (need root). Using existing pool."
fi
# Prefer 'always' so MADV_HUGEPAGE ranges can be promoted at fault time.
if [[ -w /sys/kernel/mm/transparent_hugepage/enabled ]]; then
  echo always > /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null && \
    echo "OK: THP=always"
fi

echo
echo "=== huge page pool: after ==="
grep -iE 'HugePages_Total|HugePages_Free' /proc/meminfo || true

echo
echo "=== building benchmark ==="
make -C "$USR" bench_tlb || { echo "build failed"; exit 1; }

echo
echo "=== dependent page-chase benchmark ==="
"$USR/bench_tlb" "$SIZE_MIB" "$PASSES"

# If perf is present, add hardware TLB counters for direct evidence.
if command -v perf >/dev/null 2>&1; then
  echo
  echo "=== perf dTLB counters (hardware evidence) ==="
  perf stat -e dTLB-loads,dTLB-load-misses,page-faults \
    "$USR/bench_tlb" "$SIZE_MIB" "$PASSES" 2>&1 | tail -12 || \
    echo "(perf could not read PMU counters -- common in VMs/containers)"
else
  echo
  echo "note: 'perf' not installed, so raw dTLB-miss counters are unavailable."
  echo "      The ns/access comparison above is still a direct measurement."
  echo "      To install: apt-get install linux-tools-common linux-tools-\$(uname -r)"
fi
