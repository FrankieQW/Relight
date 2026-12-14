#!/bin/bash
# Launch Relight on a single node with eight allocated GPUs.
set -Eeuo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
flux_prefix=/mnt/afs_fangwenqi/.local/share/mamba/envs/flux
python="$flux_prefix/bin/python"
config="$project_root/configs/train.yaml"
gpu_count=8

if [[ ! -x "$python" ]]; then
    printf 'flux Python is missing or not executable at %s\n' "$python" >&2
    exit 1
fi

export PATH="$flux_prefix/bin:/usr/bin:/bin"
unset PYTHONHOME
export PYTHONPATH="$project_root/src"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OPENCV_IO_ENABLE_OPENEXR=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
unset NCCL_P2P_DISABLE NCCL_SHM_DISABLE NCCL_NET NCCL_CUMEM_ENABLE NCCL_CUMEM_HOST_ENABLE NCCL_IB_DISABLE

cd "$project_root"
if [[ "${1:-}" == "--check-config" || "${1:-}" == "--check-data" ]]; then
    exec "$python" train.py --config "$config" "$@"
fi

run_name="$("$python" - "$config" <<'PY'
from pathlib import Path
import sys

from tokenlight_flux.config import load_config

config = load_config(sys.argv[1])
name = config["train"]["run_name"]
destination = Path(config["paths"]["output_root"]).expanduser() / name
if destination.exists():
    raise SystemExit(f"Run directory already exists: {destination}. Set a new train.run_name.")
print(name)
PY
)"
log_dir="$project_root/logs/$run_name"
mkdir -p -- "$log_dir"
log_file="$(mktemp --suffix=.log "$log_dir/train_XXXXXXXX")"
exec > >(tee -a "$log_file") 2>&1
printf 'Training log: %s\n' "$log_file"
printf 'Command: %q ' "$0" "$@"
printf '\n'
"$python" train.py --config "$config" --check-config

"$python" - "$gpu_count" <<'PY'
import sys
import torch

expected = int(sys.argv[1])
devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
if len(devices) != expected or any("A100" not in name for name in devices):
    raise SystemExit(f"Expected {expected} visible A100 GPUs, found {devices}")
print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, devices: {devices}")
PY

"$python" -m torch.distributed.run --standalone --nnodes=1 \
    --nproc-per-node="$gpu_count" scripts/check_nccl.py
exec "$python" -m torch.distributed.run --standalone --nnodes=1 \
    --nproc-per-node="$gpu_count" train.py --config "$config" "$@"
