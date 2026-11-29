#!/bin/sh
set -e
gcc -O3 -std=c11 -mtune=skylake -fomit-frame-pointer -mavx2 -mbmi -mbmi2 -mpopcnt -msse4.2 \
    -fPIC -shared -nostdlib -ffreestanding -fno-builtin -fno-stack-protector -fno-plt \
    -fno-asynchronous-unwind-tables -fno-ident -fvisibility=hidden \
    -Wall -Wextra -Werror \
    -Wl,--gc-sections,-z,now,-z,norelro,-z,noseparate-code,-s \
    -DOUT_CAP=262144 -DEMIT_MODE=2 -DUSE_S16 -DUSE_PIPE_PREF -DNO_SSE2 \
    -DUSE_P80 -DUSE_LIS_I2 -DUSE_FAST_SCANB -DUSE_FUSED16_SCANB \
    native.c -o d.node
ls -la d.node
