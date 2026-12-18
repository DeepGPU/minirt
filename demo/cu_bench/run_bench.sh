#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-bench_out}"
BIN="${BIN:-bazel-bin/demo/cu_bench}"
FB="${FB:-bazel-bin/demo/fb_info}"
COUNTER="${COUNTER:-bazel-bin/demo/ioctl_count}"
HOOK="$PWD/bazel-bin/demo/libmini_cu_hook.so"
COUNT="${COUNT:-10000}"
MAX_BYTES="${MAX_BYTES:-67108864}"
RUNS="${RUNS:-5}"

for f in "$BIN" "$FB" "$COUNTER" "$HOOK"; do
    [[ -e "$f" ]] || { echo "missing $f; build it first" >&2; exit 1; }
done
mkdir -p "$OUT"

exec 7<> /dev/nvidia0
sleep 1

run() {
    local label="$1"; shift
    if [[ "$label" == mini ]]; then
        LD_PRELOAD="$HOOK" "$BIN" "$@" --label mini
    else
        "$BIN" "$@" --label cuda
    fi
}

split_memcpy() {
    local label="$1" file="$2"
    for direction in h2d d2h; do
        {
            echo "size_bytes,median_us,p95_us,gib_per_s"
            awk -F, -v d="$direction" 'NR > 1 && $2 == d { print $3 "," $5 "," $6 "," $8 }' "$file"
        } > "$OUT/memcpy_${direction}_${label}.csv"
    done
}

launch_cdf() {
    local label="$1" file="$2"
    {
        echo "latency_us,fraction"
        awk -F, 'NR > 1 { print $3 }' "$file" | sort -n | awk '
            { v[NR] = $1 }
            END {
                step = int(NR / 400); if (step < 1) step = 1
                for (i = 1; i <= NR; i += step) printf "%s,%.6f\n", v[i], i / NR
                printf "%s,1.000000\n", v[NR]
            }'
    } > "$OUT/launch_cdf_${label}.csv"
}

echo "== 1. memcpy latency and bandwidth" >&2
for label in cuda mini; do
    run "$label" memcpy --max-bytes "$MAX_BYTES" > "$OUT/memcpy_${label}.csv"
    split_memcpy "$label" "$OUT/memcpy_${label}.csv"
done

for label in cuda mini; do
    run "$label" memcpy --pinned --max-bytes "$MAX_BYTES" > "$OUT/memcpy_${label}_pinned.csv"
    split_memcpy "${label}pinned" "$OUT/memcpy_${label}_pinned.csv"
done

echo "== 2. kernel launch round trip" >&2
for label in cuda mini; do
    run "$label" launch --count "$COUNT" > "$OUT/launch_${label}.csv"
    launch_cdf "$label" "$OUT/launch_${label}.csv"
done

echo "== 3. start-up: time, ioctl count, device memory" >&2
{
    echo "runtime,run,phase,ms_since_start"
    for label in cuda mini; do
        for i in $(seq 1 "$RUNS"); do
            run "$label" startup | awk -F, -v r="$i" 'NR > 1 { print $1 "," r "," $2 "," $3 }'
        done
    done
} > "$OUT/startup_time.csv"

{
    echo "runtime,ioctl_calls,nvidia_opens"
    for label in cuda mini; do
        if [[ "$label" == mini ]]; then
            counts=$("$COUNTER" env LD_PRELOAD="$HOOK" "$BIN" startup --label mini 2>&1 > /dev/null | tail -1)
        else
            counts=$("$COUNTER" "$BIN" startup --label cuda 2>&1 > /dev/null | tail -1)
        fi
        echo "$label,$counts"
    done
} > "$OUT/startup_syscalls.csv"

{
    echo "runtime,heap_size_kib,free_before_kib,free_during_kib,used_kib"
    for label in cuda mini; do
        before=$("$FB")
        fifo=$(mktemp -u); mkfifo "$fifo"
        ready=$(mktemp)
        if [[ "$label" == mini ]]; then
            LD_PRELOAD="$HOOK" "$BIN" startup --hold --label mini < "$fifo" > /dev/null 2> "$ready" &
        else
            "$BIN" startup --hold --label cuda < "$fifo" > /dev/null 2> "$ready" &
        fi
        pid=$!
        exec 9> "$fifo"
        for _ in $(seq 1 200); do
            grep -q READY "$ready" && break
            sleep 0.05
        done
        during=$("$FB")
        echo >&9; exec 9>&-
        wait "$pid"
        rm -f "$fifo" "$ready"
        size=${before%,*}; free_before=${before#*,}; free_during=${during#*,}
        echo "$label,$size,$free_before,$free_during,$((free_before - free_during))"
    done
} > "$OUT/startup_memory.csv"

echo "done: results are in $OUT/" >&2
ls -1 "$OUT" >&2
