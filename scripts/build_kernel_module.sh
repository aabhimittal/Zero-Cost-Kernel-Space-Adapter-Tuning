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

HEADERS="/lib/modules/$(uname -r)/build"
if [[ ! -d "$HEADERS" ]]; then
  echo "ERROR: kernel headers not found at $HEADERS" >&2
  echo "Install them (see header comment) and retry. Cannot build here." >&2
  exit 1
fi

echo "[kmod] building module"
make -C "$KDIR_SRC" clean >/dev/null 2>&1 || true
make -C "$KDIR_SRC"

echo "[kmod] loading module"
if lsmod | grep -q '^zct_adapter'; then
  rmmod zct_adapter || true
fi
insmod "$KDIR_SRC/zct_adapter.ko"
dmesg | tail -n 3

echo "[kmod] building + running C test harness"
cc -Wall -O2 -I"$KDIR_SRC" -o "$USRDIR/test_device" "$USRDIR/test_device.c"
"$USRDIR/test_device"

echo "[kmod] running Python bridge self-test (should report backend=kernel)"
python3 "$USRDIR/zct_shm.py" || true

if [[ "$UNLOAD" == "1" ]]; then
  echo "[kmod] unloading"
  rmmod zct_adapter
fi
echo "[kmod] done"
