#!/bin/sh
# Build xrealtts for XREAL One Pro (aarch64, glibc 2.25, Cortex-A53 NEON)
# and optionally for local macOS host (--host).
set -e
cd "$(dirname "$0")"

if [ "$1" = "--host" ]; then
    cc -O3 -std=c99 -Wall -Wextra xrealtts.c -lm -lpthread -o xrealtts-host
    ls -lh xrealtts-host
    exit 0
fi

zig cc -target aarch64-linux-gnu.2.25 -mcpu=cortex_a53 -O3 -std=c99 \
    -Wall -Wextra xrealtts.c -lm -lpthread -ldl -o xrealtts
llvm-strip xrealtts 2>/dev/null || /opt/homebrew/opt/llvm/bin/llvm-strip xrealtts 2>/dev/null || true
ls -lh xrealtts
