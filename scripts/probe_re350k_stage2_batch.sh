#!/usr/bin/env bash
# Find the largest measured per-GPU batch with room left on both GPUs.
set -euo pipefail

if [[ $# -ne 3 ]]; then
    printf 'Usage: bash %s <data archive> <stage1 raw checkpoint> <output root>\n' "$0" >&2
    exit 2
fi

archive=$(realpath -- "$1")
checkpoint=$(realpath -- "$2")
[[ -d "$archive" && -f "$checkpoint" ]] || { printf 'Input archive or checkpoint is missing.\n' >&2; exit 2; }
mkdir -p -- "$3"
output=$(realpath -- "$3")
probe_root="$output/batch-probes"
mkdir -p -- "$probe_root"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

probe_batch() {
    local batch=$1 run_dir="$probe_root/batch-$1" log="$probe_root/batch-$1.log" status
    local receipt="$run_dir/batch_probe.json"
    if [[ -f "$receipt" ]]; then
        printf 'Reusing measured batch %d from %s\n' "$batch" "$receipt"
    elif [[ -f "$log" ]] && rg -qi 'out of memory|OutOfMemoryError|_STATUS_ALLOC_FAILED' "$log"; then
        printf 'Batch %d previously exceeded GPU memory.\n' "$batch"
        return 1
    elif [[ -e "$run_dir" || -e "$log" ]]; then
        printf 'Existing batch %d probe has no completed receipt. See %s\n' "$batch" "$run_dir" >&2
        return 2
    else
        printf 'Probing %d windows per GPU, log %s\n' "$batch" "$log"
        if ! CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" \
        .venv/bin/torchrun --standalone --nnodes=1 --nproc-per-node=2 \
        scripts/run_re350k_stage2_variant.py --data-archive "$archive" \
        --stage1-checkpoint "$checkpoint" --output-dir "$run_dir" \
        --per-gpu-batch "$batch" --probe-updates 3 --epochs 1 >"$log" 2>&1; then
            if rg -qi 'out of memory|OutOfMemoryError|_STATUS_ALLOC_FAILED' "$log"; then
                printf 'Batch %d exceeded GPU memory.\n' "$batch"
                return 1
            fi
            tail -n 25 -- "$log" >&2
            return 2
        fi
    fi

    if .venv/bin/python - "$receipt" <<'PY'
import json
from math import isfinite
from pathlib import Path
import sys

probe = json.loads(Path(sys.argv[1]).read_text())
alloc, reserved, capacity = (
    probe[name] for name in ("peak_allocated_gib", "peak_reserved_gib", "capacity_gib")
)
if any(len(values) != 2 for values in (alloc, reserved, capacity)):
    raise ValueError("Probe must record both GPUs")
for used, held, total in zip(alloc, reserved, capacity, strict=True):
    if not all(isfinite(value) for value in (used, held, total)) or not 0 < used <= held <= total:
        raise ValueError("Invalid GPU memory measurements")
headroom = [total - held for total, held in zip(capacity, reserved, strict=True)]
print(f"Allocated {alloc} GiB, reserved {reserved} GiB, minimum headroom {min(headroom):.2f} GiB")
sys.exit(0 if min(headroom) >= 5.0 else 3)
PY
    then
        return 0
    else
        status=$?
        if [[ "$status" -eq 3 ]]; then
            return 1
        fi
        return 2
    fi
}

# Start from the first registered candidate and bracket the memory limit.
accepted=0
rejected=0
batch=8
while true; do
    if probe_batch "$batch"; then
        accepted=$batch
    else
        status=$?
        if [[ "$status" -ne 1 ]]; then
            printf 'GPU probe failed. See %s/batch-%d.log\n' "$probe_root" "$batch" >&2
            exit "$status"
        fi
        rejected=$batch
    fi
    if (( batch == 8 )); then
        if (( rejected == 8 )); then
            batch=7
        else
            batch=9
        fi
    elif (( rejected == 0 )); then
        batch=$((accepted + (accepted + 1) / 2))
    elif (( rejected - accepted > 1 )); then
        batch=$(((accepted + rejected) / 2))
    else
        break
    fi
done
if (( accepted == 0 )); then
    printf 'No batch retained 5 GiB of reserved-memory headroom per GPU. See %s\n' "$probe_root" >&2
    exit 1
fi

.venv/bin/python - "$probe_root" "$accepted" "$rejected" "$output/batch_selection.json" <<'PY'
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

directory, accepted, rejected, destination = sys.argv[1:]
receipt = Path(directory) / f"batch-{accepted}" / "batch_probe.json"
probe = json.loads(receipt.read_text())
selection = dict(
    probe,
    per_gpu_batch=int(accepted),
    first_rejected_per_gpu_batch=int(rejected),
    min_reserved_headroom_gib=5.0,
    allocated_at_least_60_gib_on_both=min(probe["peak_allocated_gib"]) >= 60.0,
    probe_receipt=str(receipt),
)
destination = Path(destination)
with NamedTemporaryFile(mode="w", prefix=".batch_selection.", dir=destination.parent, delete=False) as handle:
    json.dump(selection, handle, indent=2)
    handle.write("\n")
Path(handle.name).replace(destination)
if not selection["allocated_at_least_60_gib_on_both"]:
    print("The selected batch stayed below 60 GiB allocated on at least one GPU.")
print(f"SELECTED_PER_GPU_BATCH={accepted}")
print(f"Selection record: {destination}")
PY
