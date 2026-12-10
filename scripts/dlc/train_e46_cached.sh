#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TORCH_HOME="${ROI_E46_TORCH_HOME:-/mnt/nas_data/guqiupeng/checkpoint_nes/pretrained/torch}"
if [[ "$TORCH_HOME" != /* ]]; then
    printf 'ROI_E46_TORCH_HOME must be an absolute path: %s\n' "$TORCH_HOME" >&2
    exit 1
fi
weight="$TORCH_HOME/hub/checkpoints/convnext_base-6075fbad.pth"
digest=6075fbad31c688f9ed013922a59daf0fc2f4dc12e6e43bc01fa840c7bd1ca2cd

if ! printf '%s  %s\n' "$digest" "$weight" | sha256sum --check --status; then
    printf 'Missing or invalid ConvNeXt-B weight: %s\n' "$weight" >&2
    exit 1
fi
printf 'Verified ConvNeXt-B cache: %s (sha256=%s)\n' "$weight" "$digest"
exec bash "$script_dir/train_e46.sh" "$@"
