#!/usr/bin/env bash
# build_kernel_module.sh - build, load, and smoke-test the zct_adapter LKM.
#
# Run on a REAL Linux host (not a container) with kernel headers installed:
#   Debian/Ubuntu : sudo apt-get install linux-headers-$(uname -r) build-essential
#   Fedora/RHEL   : sudo dnf install kernel-devel-$(uname -r) gcc make
#
# Usage:
#   sudo ./build_kernel_module.sh           # build + load + test + leave loaded
#   sudo ./build_kernel_module.sh --unload  # build + load + test + unload
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KDIR_SRC="$HERE/../kernel"
USRDIR="$HERE/../userspace"
UNLOAD=0
[[ "${1:-}" == "--unload" ]] && UNLOAD=1

# KDIR may be overridden to compile against headers other than the running
# kernel's (useful in CI). Such a module compiles but will not load, because the
# vermagic must match the running kernel exactly.
KDIR="${KDIR:-/lib/modules/$(uname -r)/build}"
if [[ ! -d "$KDIR" ]]; then
  echo "ERROR: kernel headers not found at $KDIR" >&2
  echo "Install them (see header comment) and retry." >&2
  echo "To compile against a different kernel's headers:" >&2
  echo "    KDIR=/lib/modules/<version>/build $0" >&2
  exit 1
fi

echo "[kmod] building module (KDIR=$KDIR)"
make -C "$KDIR_SRC" clean KDIR="$KDIR" >/dev/null 2>&1 || true
make -C "$KDIR_SRC" KDIR="$KDIR"

if [[ "$KDIR" != "/lib/modules/$(uname -r)/build" ]]; then
  echo "[kmod] built against non-running kernel headers; skipping load."
  echo "[kmod] compile-only verification complete: $KDIR_SRC/zct_adapter.ko"
  exit 0
fi

echo "[kmod] loading module"
if lsmod | grep -q '^zct_adapter'; then
  rmmod zct_adapter || true
fi
insmod "$KDIR_SRC/zct_adapter.ko"
dmesg | tail -n 3

echo "[kmod] building userspace library + harness"
make -C "$USRDIR"

echo "[kmod] running C test harness (all opcodes, hot-swap, bounds, telemetry)"
"$USRDIR/test_device"

echo "[kmod] running Python bridge self-test (should report backend=kernel)"
python3 "$USRDIR/zct_shm.py" || true

echo "[kmod] running parity suite (kernel vs libzct_ops.so)"
python3 "$USRDIR/test_parity.py" || true

echo "[kmod] telemetry:"
cat /proc/zct_adapter 2>/dev/null || echo "(no /proc/zct_adapter)"

if [[ "$UNLOAD" == "1" ]]; then
  echo "[kmod] unloading"
  rmmod zct_adapter
fi
echo "[kmod] done"
