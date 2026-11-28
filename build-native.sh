#!/bin/sh
set -e
gcc -O3 -std=c11 -fPIC -shared -nostdlib -fno-stack-protector -fno-plt \
    -fno-asynchronous-unwind-tables -fno-ident -fvisibility=hidden \
    -Wall -Wextra -Werror \
    -Wl,--gc-sections,-z,now,-s \
    -DOUT_CAP=65536 \
    native.c -o d.node
ls -la d.node
