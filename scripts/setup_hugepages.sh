#!/usr/bin/env bash
# setup_hugepages.sh - configure HugePages to reduce TLB misses for CPU training.
#
# HugePages map memory in 2 MiB pages instead of 4 KiB, which lowers TLB pressure
# during memory-bound tensor workloads. This is best-effort: in containers the
# sysctl may be read-only, in which case we report the situation and continue.
#
# Usage:
#   sudo ./setup_hugepages.sh [NUM_HUGEPAGES]   # default 1024 (=2 GiB at 2 MiB)
set -uo pipefail

NUM="${1:-1024}"

echo "=== HugePages: before ==="
grep -iE 'HugePages_Total|HugePages_Free|Hugepagesize' /proc/meminfo || true
echo "nr_hugepages = $(cat /proc/sys/vm/nr_hugepages 2>/dev/null || echo '?')"

echo
echo "=== Requesting $NUM static huge pages ==="
if echo "$NUM" > /proc/sys/vm/nr_hugepages 2>/dev/null; then
  echo "OK: set nr_hugepages=$NUM"
else
  echo "WARN: cannot write /proc/sys/vm/nr_hugepages (need root / not permitted here)."
  echo "      On a real host run: sudo sysctl -w vm.nr_hugepages=$NUM"
fi

# Transparent Huge Pages: prefer 'madvise' so our MADV_HUGEPAGE hint is honored.
THP=/sys/kernel/mm/transparent_hugepage/enabled
if [[ -w "$THP" ]]; then
  echo madvise > "$THP" 2>/dev/null && echo "OK: THP set to madvise"
else
  echo "INFO: THP policy: $(cat "$THP" 2>/dev/null || echo 'unavailable')"
fi

echo
echo "=== HugePages: after ==="
grep -iE 'HugePages_Total|HugePages_Free|Hugepagesize' /proc/meminfo || true
echo "nr_hugepages = $(cat /proc/sys/vm/nr_hugepages 2>/dev/null || echo '?')"

echo
echo "To make static HugePages persistent across reboots, add to /etc/sysctl.conf:"
echo "    vm.nr_hugepages = $NUM"
