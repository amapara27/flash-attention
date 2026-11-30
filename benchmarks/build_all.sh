#!/usr/bin/env bash
# builds one bench binary per stage in parallel; logs to bin/build_<name>.log
cd "$(dirname "$0")"
mkdir -p bin
FLAGS="-O3 -arch=${CUDA_ARCH:-sm_86} -lineinfo -std=c++17"

build() {   # build <out-name> <extra nvcc args...>
    local name=$1; shift
    rm -f "bin/$name"
    if nvcc $FLAGS "$@" bench.cu -o "bin/$name" > "bin/build_$name.log" 2>&1; then
        echo "OK   $name"
    else
        echo "FAIL $name (see bin/build_$name.log)"
    fi
}

names=()
for s in "${@:-1 2 3 4 5 6 7 8 9 10 11 12}"; do
    for st in $s; do build "bench_s$st" "-DSTAGE=$st" & names+=("bench_s$st"); done
done
if [[ $# -eq 0 ]]; then
    for st in 8 10 11 12; do build "bench_s${st}_odd" -DSTAGE=$st -DODD_SHAPES & names+=("bench_s${st}_odd"); done
fi
wait
# non-zero exit if any binary is missing, so make / CI notice a failed build
missing=0
for n in "${names[@]}"; do [[ -x "bin/$n" ]] || missing=$((missing + 1)); done
[[ $missing -eq 0 ]] || { echo "$missing build(s) failed"; exit 1; }
