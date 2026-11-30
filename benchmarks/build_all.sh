#!/usr/bin/env bash
# builds one bench binary per stage in parallel; logs to bin/build_<name>.log
cd "$(dirname "$0")"
mkdir -p bin
FLAGS="-O3 -arch=sm_86 -lineinfo -std=c++17"

build() {   # build <out-name> <extra nvcc args...>
    local name=$1; shift
    if nvcc $FLAGS "$@" bench.cu -o "bin/$name" > "bin/build_$name.log" 2>&1; then
        echo "OK   $name"
    else
        echo "FAIL $name (see bin/build_$name.log)"
    fi
}

for s in "${@:-1 2 3 4 5 6 7 8 9 10 11}"; do
    for st in $s; do build "bench_s$st" "-DSTAGE=$st" & done
done
if [[ $# -eq 0 ]]; then
    for st in 8 10 11; do build "bench_s${st}_odd" -DSTAGE=$st -DODD_SHAPES & done
fi
wait
