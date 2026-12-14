#!/usr/bin/env bash
set -Eeuo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
python=/mnt/afs_fangwenqi/.local/share/mamba/envs/flux/bin/python
checkpoint="$root/checkpoint/flux_kontext_a100_8x_256_in_scene_light_world_off/best_checkpoint"
config="$root/configs/train.yaml"
batch_size="${1:-3}"
if [[ ! "$batch_size" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Usage: %s [batch_size]\n' "$0" >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONNOUSERSITE=1
unset PYTHONHOME
inputs=/mnt/afs_fangwenqi
cd "$root"
"$python" -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else "CUDA unavailable")'
mkdir -p -- "$root/logs"
logs="$(mktemp -d "$root/logs/infer_world_off_best_XXXXXXXX")"
printf 'Logs: %s\n' "$logs"
cp -- "$config" "$logs/config.yaml"
config="$logs/config.yaml"
cp -- "$checkpoint/best_validation.json" "$logs/best_validation.json"
exec >> "$logs/progress.log" 2>&1
printf 'Checkpoint: %s\nBatch limit: %s\n' "$checkpoint" "$batch_size"
trap 'printf "%s Failed at line %s\n" "$(date -Is)" "$LINENO"' ERR
run() {
    local name="$1" tasks="$2" image="$3"
    shift 3
    local log="$logs/$name.log"
    printf '%s Start %s tasks=%s\n' "$(date -Is)" "$name" "$tasks"
    "$python" -u tools/infer_four.py "$image" --config "$config" --lora "$checkpoint" --tasks "$tasks" --batch-size "$batch_size" "$@" > "$log" 2>&1
    grep '^/.*\.png$' "$log" >> "$logs/results.txt"
    printf '%s Done %s\n' "$(date -Is)" "$name"
}
run input 3 "$inputs/input.png" --mask "$inputs/mask.png"
run input2 3 "$inputs/input2.png" --mask "$inputs/mask2.png"
run portrait 0,1,2 "$inputs/portrait.png"
printf '%s Completed\n' "$(date -Is)"
