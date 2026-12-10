#!/usr/bin/env bash
set -euo pipefail
# 在容器私有的只读版本归档展开目录调用，不操作共享 checkout。
row=${1:?expected row 3, 2 or 1}
mode=${2:-full}
case "$row" in 1|2|3) ;; *) exit 2 ;; esac
case "$mode" in
  full) devices=16; epoch=23; batch=16 ;;
  smoke) devices=2; epoch=0; batch=1 ;;
  *) exit 2 ;;
esac
py=${PYTHON:-/usr/local/bin/python}
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TORCH_HOME=/mnt/nas_data/guqiupeng/checkpoint_nes/pretrained/torch
ckroot=/mnt/nas_data/guqiupeng/checkpoint_nes
"$py" -c 'import sys,torch; n=torch.cuda.device_count(); sys.exit(0 if n==int(sys.argv[1]) else f"Expected {sys.argv[1]} devices, found {n}")' "$devices"
printf '%s  %s\n' 0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a "$TORCH_HOME/hub/checkpoints/resnet50-0676ba61.pth" 850d60f7a3894000153e9479e3d67869d55f74ae94aa73abc945a7f5cdd72ddb ckpts/centerpoint_vox01_128x128_20e_10sweeps.pth eb2b63510e2709e0d18bd4a478af0e92f10820c0c7eee6fae618448362aec36f data/nuScenes/nuscenes_infos_val.pkl 4f38ffbf47c3225bab1ae4b42be81700475887e766db97cd675ad39eba2ad8b1 data/nuScenes/nuscenes_infos_train.pkl | sha256sum -c -
config="configs/experiments/r50_ablation_row$row.yaml"
name="r50_ablation_row$row"
train_extra=()
eval_opts=()
metrics=true
if [[ "$mode" = smoke ]]; then
  name="${name}_smoke"
  train_extra=(runtime.max_epochs=1 runtime.limit_train_batches=1)
  eval_opts=(--limit-test-batches 1)
  metrics=false
fi
id=$(date -u +%Y%m%d_%H%M%S)
run="${name}_$id"
job="$PWD/outputs/r50_ablation_jobs/$run"
mkdir -p "$(dirname "$job")"
mkdir "$job"
stage=preflight
trap 'rc=$?; printf "%s\t%s\n" "$stage" "$rc" > "$job/exit.tsv"' EXIT
test ! -e "outputs/$run" && test ! -e "$ckroot/$run" || exit 3
out=$(realpath outputs)/evaluation/"${run}_previous_valid"
test ! -e "$out"
stage=build
"$py" setup.py build_ext --inplace >"$job/build.log" 2>&1
stage=train
train=("$py" tools/train.py --config "$config" "experiment.name=$name" "runtime.output_dir=outputs/$name" "runtime.run_id=$id" "runtime.gpus=$devices" runtime.num_nodes=1 "runtime.batch_size_per_device=$batch" runtime.accumulate_grad_batches=1 "${train_extra[@]}")
printf '%q ' "${train[@]}" >"$job/train.argv"
"${train[@]}" >"$job/train.log" 2>&1
printf '0\n' >"$job/train.exit"
weight=$(printf '%s/%s/epoch_%02d.ckpt' "$ckroot" "$run" "$epoch")
test -s "$weight"
stage=val
eval_cmd=("$py" scripts/r50/evaluate_history.py --history-fallback previous_valid --config "outputs/$run/resolved_config.yaml" --checkpoint "$weight" --output-dir "$out" "${eval_opts[@]}" runtime.gpus=2 runtime.num_nodes=1 "runtime.batch_size_per_device=$batch" "evaluation.run_metrics=$metrics")
printf '%q ' "${eval_cmd[@]}" >"$job/val.argv"
# 保留容器分配的设备映射，Lightning 从可见设备中使用前两张。
"${eval_cmd[@]}" >"$job/val.log" 2>&1
printf '0\n' >"$job/val.exit"
stage=verify
if [[ "$mode" = full ]]; then
  "$py" scripts/r50/verify_val.py "$out" --output "$job/summary.json"
else
  test -s "$out/predictions_rank_0.pt"
  test -s "$out/predictions_rank_1.pt"
fi
stage=complete
