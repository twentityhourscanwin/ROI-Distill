#!/usr/bin/env bash
# 发布时在此行之后插入只读运行身份，提交前核对整份脚本摘要。
set -euo pipefail
: "${group:?}" "${role:?}" "${run_id:?}" "${manifest_sha:?}" "${script_sha:?}" "${commit:?}"
[[ $group =~ ^[bcde]$ && $role =~ ^(train|val)$ && $run_id =~ ^[0-9]{8}_[0-9]{6}$ ]]
base=/mnt/nas_data/guqiupeng/ROI_LABEL_DISTILL
release="$base/maintenance/e48/$group"
cd "$base/worktrees/e48/$group"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export TORCH_HOME=/mnt/nas_data/guqiupeng/checkpoint_nes/pretrained/torch
export LABELDISTILL_RUN_ID="$run_id" MAX_JOBS=4
printf '%s  %s\n' "$manifest_sha" "$release/manifest.json" "$script_sha" scripts/dlc/e48.py | sha256sum --check
[[ $(git rev-parse HEAD) == "$commit" ]]
git diff --exit-code --quiet HEAD --
cache=$(mktemp -d "$base/e48-$group-$role.XXXXXXXX")
export TMPDIR="$cache" XDG_CACHE_HOME="$cache" MPLCONFIGDIR="$cache/mpl"
export TORCH_EXTENSIONS_DIR="$cache/extensions" TRITON_CACHE_DIR="$cache/triton"
export CUDA_CACHE_PATH="$cache/cuda"
echo "E48 $role $group $commit $run_id $PWD"
exec /usr/local/bin/python -u scripts/dlc/e48.py "$role" "$group"
