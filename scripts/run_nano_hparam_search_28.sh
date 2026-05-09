#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/liushipeng/Desktop/room_cloud"
SPT_ROOT="$ROOT/third_party/superpoint_transformer"
PRETRAIN_CKPT="logs/paper_s3dis_5c_pretrain_nano/checkpoints/last.ckpt"
EXPERIMENT="semantic/roughrooms_transfer_multitask"
RUN_PREFIX="logs/search_nano_28"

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

# stage1: 9 runs
run_train "$RUN_PREFIX/stage1_dw0.2_bw0.2" model.direction_loss_weight=0.2 model.boundary_loss_weight=0.2 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage1_dw0.2_bw0.5" model.direction_loss_weight=0.2 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage1_dw0.2_bw1.0" model.direction_loss_weight=0.2 model.boundary_loss_weight=1.0 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage1_dw0.5_bw0.2" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.2 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage1_dw0.5_bw0.5" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage1_dw0.5_bw1.0" model.direction_loss_weight=0.5 model.boundary_loss_weight=1.0 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage1_dw1.0_bw0.2" model.direction_loss_weight=1.0 model.boundary_loss_weight=0.2 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage1_dw1.0_bw0.5" model.direction_loss_weight=1.0 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage1_dw1.0_bw1.0" model.direction_loss_weight=1.0 model.boundary_loss_weight=1.0 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0

# stage2: 6 runs, fixed base dw=0.5 bw=0.5
run_train "$RUN_PREFIX/stage2_dw0.5_bw0.5_dcw0.02_dct0.1" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=true model.direction_consistency_loss_weight=0.02 model.direction_consistency_boundary_threshold=0.1 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage2_dw0.5_bw0.5_dcw0.02_dct0.2" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=true model.direction_consistency_loss_weight=0.02 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage2_dw0.5_bw0.5_dcw0.05_dct0.1" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=true model.direction_consistency_loss_weight=0.05 model.direction_consistency_boundary_threshold=0.1 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage2_dw0.5_bw0.5_dcw0.05_dct0.2" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=true model.direction_consistency_loss_weight=0.05 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage2_dw0.5_bw0.5_dcw0.1_dct0.1" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=true model.direction_consistency_loss_weight=0.1 model.direction_consistency_boundary_threshold=0.1 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage2_dw0.5_bw0.5_dcw0.1_dct0.2" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=true model.direction_consistency_loss_weight=0.1 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0

# stage3: 9 runs, fixed base dw=0.5 bw=0.5
run_train "$RUN_PREFIX/stage3_dw0.5_bw0.5_baw0.1_bag0.5" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=true model.boundary_aware_semantic_loss_weight=0.1 model.boundary_aware_semantic_gamma=0.5
run_train "$RUN_PREFIX/stage3_dw0.5_bw0.5_baw0.1_bag1.0" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=true model.boundary_aware_semantic_loss_weight=0.1 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage3_dw0.5_bw0.5_baw0.1_bag2.0" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=true model.boundary_aware_semantic_loss_weight=0.1 model.boundary_aware_semantic_gamma=2.0
run_train "$RUN_PREFIX/stage3_dw0.5_bw0.5_baw0.2_bag0.5" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=true model.boundary_aware_semantic_loss_weight=0.2 model.boundary_aware_semantic_gamma=0.5
run_train "$RUN_PREFIX/stage3_dw0.5_bw0.5_baw0.2_bag1.0" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=true model.boundary_aware_semantic_loss_weight=0.2 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage3_dw0.5_bw0.5_baw0.2_bag2.0" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=true model.boundary_aware_semantic_loss_weight=0.2 model.boundary_aware_semantic_gamma=2.0
run_train "$RUN_PREFIX/stage3_dw0.5_bw0.5_baw0.3_bag0.5" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=true model.boundary_aware_semantic_loss_weight=0.3 model.boundary_aware_semantic_gamma=0.5
run_train "$RUN_PREFIX/stage3_dw0.5_bw0.5_baw0.3_bag1.0" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=true model.boundary_aware_semantic_loss_weight=0.3 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage3_dw0.5_bw0.5_baw0.3_bag2.0" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=true model.boundary_aware_semantic_loss_weight=0.3 model.boundary_aware_semantic_gamma=2.0

# stage4: 4 runs, fixed best guesses dcw=0.05 dct=0.2 baw=0.1 bag=1.0
run_train "$RUN_PREFIX/stage4_baseline" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage4_dc" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=true model.direction_consistency_loss_weight=0.05 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=false model.boundary_aware_semantic_loss_weight=0.0 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage4_ba" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=false model.direction_consistency_loss_weight=0.0 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=true model.boundary_aware_semantic_loss_weight=0.1 model.boundary_aware_semantic_gamma=1.0
run_train "$RUN_PREFIX/stage4_dc_ba" model.direction_loss_weight=0.5 model.boundary_loss_weight=0.5 model.enable_direction_consistency_loss=true model.direction_consistency_loss_weight=0.05 model.direction_consistency_boundary_threshold=0.2 model.enable_boundary_aware_semantic_loss=true model.boundary_aware_semantic_loss_weight=0.1 model.boundary_aware_semantic_gamma=1.0
