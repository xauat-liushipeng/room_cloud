#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/liushipeng/Desktop/room_cloud"
SPT_ROOT="$ROOT/third_party/superpoint_transformer"
PRETRAIN_CKPT="logs/paper_s3dis_5c_pretrain_nano/checkpoints/last.ckpt"
EXPERIMENT="semantic/roughrooms_transfer_multitask"
RUN_PREFIX="logs/search_nano"

run_train() {
  local run_dir="$1"
  shift 1
  conda run -n cloud bash -lc "
    cd '$SPT_ROOT'
    export MPLCONFIGDIR=/tmp/matplotlib
    export SPT_PREPROCESS_DEVICE=cpu
    python src/train.py \
      experiment=$EXPERIMENT \
      hydra.run.dir=$run_dir \
      model.pretrained_ckpt_path=$PRETRAIN_CKPT \
      model.enable_direction_guided_module=false \
      model.enable_boundary_feature_modulation=false \
      $*
  "
}

stage1() {
  local dws=(0.2 0.5 1.0)
  local bws=(0.2 0.5 1.0)
  for dw in "${dws[@]}"; do
    for bw in "${bws[@]}"; do
      run_train \
        "$RUN_PREFIX/stage1_dw${dw}_bw${bw}" \
        model.direction_loss_weight=$dw \
        model.boundary_loss_weight=$bw \
        model.enable_direction_consistency_loss=false \
        model.direction_consistency_loss_weight=0.0 \
        model.direction_consistency_boundary_threshold=0.2 \
        model.enable_boundary_aware_semantic_loss=false \
        model.boundary_aware_semantic_loss_weight=0.0 \
        model.boundary_aware_semantic_gamma=1.0
    done
  done
}

stage2() {
  local base_dw="${BASE_DIRECTION_LOSS_WEIGHT:-0.5}"
  local base_bw="${BASE_BOUNDARY_LOSS_WEIGHT:-0.5}"
  local dcws=(0.02 0.05 0.1)
  local dcts=(0.1 0.2)
  for dcw in "${dcws[@]}"; do
    for dct in "${dcts[@]}"; do
      run_train \
        "$RUN_PREFIX/stage2_dw${base_dw}_bw${base_bw}_dcw${dcw}_dct${dct}" \
        model.direction_loss_weight=$base_dw \
        model.boundary_loss_weight=$base_bw \
        model.enable_direction_consistency_loss=true \
        model.direction_consistency_loss_weight=$dcw \
        model.direction_consistency_boundary_threshold=$dct \
        model.enable_boundary_aware_semantic_loss=false \
        model.boundary_aware_semantic_loss_weight=0.0 \
        model.boundary_aware_semantic_gamma=1.0
    done
  done
}

stage3() {
  local base_dw="${BASE_DIRECTION_LOSS_WEIGHT:-0.5}"
  local base_bw="${BASE_BOUNDARY_LOSS_WEIGHT:-0.5}"
  local baws=(0.1 0.2 0.3)
  local bags=(0.5 1.0 2.0)
  for baw in "${baws[@]}"; do
    for bag in "${bags[@]}"; do
      run_train \
        "$RUN_PREFIX/stage3_dw${base_dw}_bw${base_bw}_baw${baw}_bag${bag}" \
        model.direction_loss_weight=$base_dw \
        model.boundary_loss_weight=$base_bw \
        model.enable_direction_consistency_loss=false \
        model.direction_consistency_loss_weight=0.0 \
        model.direction_consistency_boundary_threshold=0.2 \
        model.enable_boundary_aware_semantic_loss=true \
        model.boundary_aware_semantic_loss_weight=$baw \
        model.boundary_aware_semantic_gamma=$bag
    done
  done
}

stage4() {
  local base_dw="${BASE_DIRECTION_LOSS_WEIGHT:-0.5}"
  local base_bw="${BASE_BOUNDARY_LOSS_WEIGHT:-0.5}"
  local best_dcw="${BEST_DIRECTION_CONSISTENCY_WEIGHT:-0.05}"
  local best_dct="${BEST_DIRECTION_CONSISTENCY_THRESHOLD:-0.2}"
  local best_baw="${BEST_BOUNDARY_AWARE_WEIGHT:-0.1}"
  local best_bag="${BEST_BOUNDARY_AWARE_GAMMA:-1.0}"

  run_train \
    "$RUN_PREFIX/stage4_baseline" \
    model.direction_loss_weight=$base_dw \
    model.boundary_loss_weight=$base_bw \
    model.enable_direction_consistency_loss=false \
    model.direction_consistency_loss_weight=0.0 \
    model.direction_consistency_boundary_threshold=$best_dct \
    model.enable_boundary_aware_semantic_loss=false \
    model.boundary_aware_semantic_loss_weight=0.0 \
    model.boundary_aware_semantic_gamma=$best_bag

  run_train \
    "$RUN_PREFIX/stage4_dc" \
    model.direction_loss_weight=$base_dw \
    model.boundary_loss_weight=$base_bw \
    model.enable_direction_consistency_loss=true \
    model.direction_consistency_loss_weight=$best_dcw \
    model.direction_consistency_boundary_threshold=$best_dct \
    model.enable_boundary_aware_semantic_loss=false \
    model.boundary_aware_semantic_loss_weight=0.0 \
    model.boundary_aware_semantic_gamma=$best_bag

  run_train \
    "$RUN_PREFIX/stage4_ba" \
    model.direction_loss_weight=$base_dw \
    model.boundary_loss_weight=$base_bw \
    model.enable_direction_consistency_loss=false \
    model.direction_consistency_loss_weight=0.0 \
    model.direction_consistency_boundary_threshold=$best_dct \
    model.enable_boundary_aware_semantic_loss=true \
    model.boundary_aware_semantic_loss_weight=$best_baw \
    model.boundary_aware_semantic_gamma=$best_bag

  run_train \
    "$RUN_PREFIX/stage4_dc_ba" \
    model.direction_loss_weight=$base_dw \
    model.boundary_loss_weight=$base_bw \
    model.enable_direction_consistency_loss=true \
    model.direction_consistency_loss_weight=$best_dcw \
    model.direction_consistency_boundary_threshold=$best_dct \
    model.enable_boundary_aware_semantic_loss=true \
    model.boundary_aware_semantic_loss_weight=$best_baw \
    model.boundary_aware_semantic_gamma=$best_bag
}

print_usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_nano_hparam_search.sh stage1
  bash scripts/run_nano_hparam_search.sh stage2
  bash scripts/run_nano_hparam_search.sh stage3
  bash scripts/run_nano_hparam_search.sh stage4
  bash scripts/run_nano_hparam_search.sh all

Optional environment variables:
  BASE_DIRECTION_LOSS_WEIGHT
  BASE_BOUNDARY_LOSS_WEIGHT
  BEST_DIRECTION_CONSISTENCY_WEIGHT
  BEST_DIRECTION_CONSISTENCY_THRESHOLD
  BEST_BOUNDARY_AWARE_WEIGHT
  BEST_BOUNDARY_AWARE_GAMMA

Defaults:
  stage2/stage3 base weights: 0.5 / 0.5
  stage4 best DC params: 0.05 / 0.2
  stage4 best BA params: 0.1 / 1.0
EOF
}

case "${1:-}" in
  stage1)
    stage1
    ;;
  stage2)
    stage2
    ;;
  stage3)
    stage3
    ;;
  stage4)
    stage4
    ;;
  all)
    stage1
    stage2
    stage3
    stage4
    ;;
  *)
    print_usage
    exit 1
    ;;
esac
