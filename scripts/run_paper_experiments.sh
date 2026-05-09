#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/liushipeng/Desktop/room_cloud"
SPT_ROOT="$ROOT/third_party/superpoint_transformer"

run_spt_train() {
  local experiment="$1"
  local run_dir="$2"
  shift 2
  conda run -n cloud bash -lc "
    cd '$SPT_ROOT'
    export MPLCONFIGDIR=/tmp/matplotlib
    export SPT_PREPROCESS_DEVICE=cpu
    python src/train.py experiment=$experiment hydra.run.dir=$run_dir $*
  "
}

run_spt_eval() {
  local experiment="$1"
  local ckpt="$2"
  local run_dir="$3"
  shift 3
  conda run -n cloud bash -lc "
    cd '$SPT_ROOT'
    export MPLCONFIGDIR=/tmp/matplotlib
    export SPT_PREPROCESS_DEVICE=cpu
    python src/eval.py experiment=$experiment ckpt_path=$ckpt hydra.run.dir=$run_dir $*
  "
}

case "${1:-}" in
  prepare)
    conda run -n cloud python -m room_cloud prepare-official-spt-data --config "$ROOT/configs/official_spt_data.yaml"
    conda run -n cloud python -m room_cloud prepare-official-s3dis-data --config "$ROOT/configs/official_s3dis_data.yaml"
    ;;
  s3dis_pretrain_nano)
    run_spt_train semantic/s3dis_room_5c_pretrain logs/paper_s3dis_5c_pretrain_nano datamodule.fold=5
    ;;
  rough_no_pretrain)
    run_spt_train semantic/roughrooms_transfer_multitask logs/paper_roughrooms_baseline_no_pretrain \
      model.pretrained_ckpt_path=null \
      model.enable_direction_consistency_loss=false \
      model.enable_boundary_aware_semantic_loss=false
    ;;
  rough_transfer_baseline)
    run_spt_train semantic/roughrooms_transfer_multitask logs/paper_roughrooms_transfer_baseline \
      model.pretrained_ckpt_path=logs/paper_s3dis_5c_pretrain_nano/checkpoints/last.ckpt \
      model.enable_direction_consistency_loss=false \
      model.enable_boundary_aware_semantic_loss=false
    ;;
  rough_ablation_dc)
    run_spt_train semantic/roughrooms_transfer_multitask logs/paper_roughrooms_ablation_dc \
      model.pretrained_ckpt_path=logs/paper_s3dis_5c_pretrain_nano/checkpoints/last.ckpt \
      model.enable_direction_consistency_loss=true \
      model.direction_consistency_loss_weight=0.1 \
      model.direction_consistency_boundary_threshold=0.2 \
      model.enable_boundary_aware_semantic_loss=false
    ;;
  rough_ablation_ba)
    run_spt_train semantic/roughrooms_transfer_multitask logs/paper_roughrooms_ablation_ba \
      model.pretrained_ckpt_path=logs/paper_s3dis_5c_pretrain_nano/checkpoints/last.ckpt \
      model.enable_direction_consistency_loss=false \
      model.enable_boundary_aware_semantic_loss=true \
      model.boundary_aware_semantic_loss_weight=0.3 \
      model.boundary_aware_semantic_gamma=1.0
    ;;
  rough_ablation_dc_ba)
    run_spt_train semantic/roughrooms_transfer_multitask logs/paper_roughrooms_ablation_dc_ba \
      model.pretrained_ckpt_path=logs/paper_s3dis_5c_pretrain_nano/checkpoints/last.ckpt \
      model.enable_direction_consistency_loss=true \
      model.direction_consistency_loss_weight=0.1 \
      model.direction_consistency_boundary_threshold=0.2 \
      model.enable_boundary_aware_semantic_loss=true \
      model.boundary_aware_semantic_loss_weight=0.3 \
      model.boundary_aware_semantic_gamma=1.0
    ;;
  rough_edge_boundary)
    run_spt_train semantic/roughrooms_transfer_multitask logs/paper_roughrooms_edge_boundary \
      model.pretrained_ckpt_path=logs/paper_s3dis_5c_pretrain_nano/checkpoints/last.ckpt \
      model.enable_direction_consistency_loss=false \
      model.enable_boundary_aware_semantic_loss=false \
      model.enable_edge_boundary_loss=true \
      model.edge_boundary_loss_weight=0.2 \
      model.edge_boundary_positive_weight=2.0
    ;;
  eval_rough_transfer_baseline)
    run_spt_eval semantic/roughrooms_transfer_multitask logs/paper_roughrooms_transfer_baseline/checkpoints/last.ckpt logs/paper_roughrooms_transfer_baseline_eval model.track_test_idx=0
    ;;
  eval_rough_ablation_dc_ba)
    run_spt_eval semantic/roughrooms_transfer_multitask logs/paper_roughrooms_ablation_dc_ba/checkpoints/last.ckpt logs/paper_roughrooms_ablation_dc_ba_eval model.track_test_idx=0
    ;;
  eval_s3dis_pretrain_nano)
    run_spt_eval semantic/s3dis_room_5c_pretrain logs/paper_s3dis_5c_pretrain_nano/checkpoints/last.ckpt logs/paper_s3dis_5c_pretrain_nano_eval datamodule.fold=5 model.track_test_idx=0
    ;;
  geometry_a1_right)
    conda run -n cloud python -m room_cloud run --config "$ROOT/configs/a1_right.yaml"
    ;;
  infer_a1_right)
    conda run -n cloud python -m room_cloud infer-official-spt-las --config "$ROOT/configs/infer_official_spt_a1_right.yaml"
    ;;
  *)
    cat <<'EOF'
Usage:
  bash scripts/run_paper_experiments.sh prepare
  bash scripts/run_paper_experiments.sh s3dis_pretrain_nano
  bash scripts/run_paper_experiments.sh rough_no_pretrain
  bash scripts/run_paper_experiments.sh rough_transfer_baseline
  bash scripts/run_paper_experiments.sh rough_ablation_dc
  bash scripts/run_paper_experiments.sh rough_ablation_ba
  bash scripts/run_paper_experiments.sh rough_ablation_dc_ba
  bash scripts/run_paper_experiments.sh rough_edge_boundary
  bash scripts/run_paper_experiments.sh eval_rough_transfer_baseline
  bash scripts/run_paper_experiments.sh eval_rough_ablation_dc_ba
  bash scripts/run_paper_experiments.sh eval_s3dis_pretrain_nano
  bash scripts/run_paper_experiments.sh geometry_a1_right
  bash scripts/run_paper_experiments.sh infer_a1_right
EOF
    exit 1
    ;;
esac
