#!/usr/bin/env bash
# Run from any working directory. Builds libopus under the ignored project cache.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mkdir -p build/opus
cd build/opus
exec 9>.build.lock
flock -n 9 || exit 75
export CUDA_VISIBLE_DEVICES="" TMPDIR="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run_opus_build() { taskset -c 0-3 "$@"; }
file=opus-1.6.1.tar.gz
pin=6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1
if [[ ! -s $file ]]; then
    run_opus_build curl -fSL --retry 2 --connect-timeout 15 --max-time 180 \
        "https://downloads.xiph.org/releases/opus/$file" -o "$file.part"
    echo "$pin  $file.part" | run_opus_build sha256sum -c -
    mv "$file.part" "$file"
fi
echo "$pin  $file" | run_opus_build sha256sum -c -
if [[ ! -f opus-1.6.1/configure ]]; then
    run_opus_build tar -xzf "$file"
fi
cd opus-1.6.1
run_opus_build ./configure --enable-shared --disable-static --disable-extra-programs --disable-doc \
    >../configure.log 2>&1 || { tail -20 ../configure.log; exit 1; }
run_opus_build make -j2 >../build.log 2>&1 || { tail -20 ../build.log; exit 1; }
run_opus_build sha256sum .libs/libopus.so
