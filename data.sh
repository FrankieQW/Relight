#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$repo_dir"

mounted_prefix="$(cd ../.. && pwd -P)/miniconda3"
env_name="${DATACOMPOSE_ENV:-datacompose}"

# Prefer the existing environment on the mounted disk over a shell's default Mamba root.
if [[ -n "${DATACOMPOSE_MAMBA_ROOT:-}" ]]; then
    export MAMBA_ROOT_PREFIX="$DATACOMPOSE_MAMBA_ROOT"
elif [[ -x "$mounted_prefix/envs/$env_name/bin/python" || -x "$mounted_prefix/bin/mamba" ]]; then
    export MAMBA_ROOT_PREFIX="$mounted_prefix"
else
    export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$mounted_prefix}"
fi
env_prefix="$MAMBA_ROOT_PREFIX/envs/$env_name"

mamba_exe="$MAMBA_ROOT_PREFIX/bin/mamba"
if [[ ! -x "$mamba_exe" ]]; then
    mamba_exe="$(type -P mamba || true)"
fi
if [[ ! -x "$mamba_exe" ]]; then
    printf 'Mamba executable not found in %s/bin or PATH. Set DATACOMPOSE_MAMBA_ROOT to the installation directory.\n' "$MAMBA_ROOT_PREFIX" >&2
    exit 1
fi

if [[ ! -x "$env_prefix/bin/python" ]]; then
    "$mamba_exe" create --yes --prefix "$env_prefix" --channel conda-forge python=3.11 pyyaml tqdm
fi

mamba_hook="$("$mamba_exe" shell hook --shell bash)"
set +u
eval "$mamba_hook"
mamba activate "$env_prefix"
set -u

# Prefer an explicitly supplied library directory, then available local dependencies.
blender_lib_dir="${BLENDER_LIBRARY_PATH:-}"
if [[ -z "$blender_lib_dir" ]]; then
    for lib_dir in "$env_prefix/lib" /tmp/datacompose-blender-libs/usr/lib/x86_64-linux-gnu; do
        if [[ -r "$lib_dir/libxkbcommon.so.0" ]]; then
            blender_lib_dir="$lib_dir"
            break
        fi
    done
fi
if [[ -n "$blender_lib_dir" ]]; then
    export LD_LIBRARY_PATH="$blender_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

blender_exe="$(python -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["render"]["blender_executable"])' "$repo_dir/configs/default.yaml")"
if ! "$blender_exe" --version >/dev/null; then
    printf 'Blender startup failed. If libxkbcommon.so.0 is missing, install libxkbcommon0 or set BLENDER_LIBRARY_PATH to its directory.\n' >&2
    exit 1
fi

export PYTHONUNBUFFERED=1
exec python "$repo_dir/render_assets.py" --config "$repo_dir/configs/default.yaml" "$@"
