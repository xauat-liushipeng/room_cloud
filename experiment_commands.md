# 论文实验命令清单

本文默认使用：

- 环境：`cloud`
- 目录：`/home/liushipeng/Desktop/room_cloud`
- 模型尺寸：默认 `nano`
- 官方 SPT 根目录：`third_party/superpoint_transformer`

下文命令按论文第 4 章组织，可直接逐条执行。

## 0. 数据准备

### 0.1 准备 roughrooms

```bash
conda run -n cloud python -m room_cloud prepare-official-spt-data --config configs/official_spt_data.yaml
```

### 0.2 准备 S3DIS

```bash
conda run -n cloud python -m room_cloud prepare-official-s3dis-data --config configs/official_s3dis_data.yaml
```

## 1. 源域预训练

### 1.1 S3DIS 5类预训练

```bash
conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cuda
python src/train.py \
  experiment=semantic/s3dis_room_5c_pretrain \
  datamodule.fold=5 \
  hydra.run.dir=logs/paper_s3dis_5c_pretrain_nano
'
```

产物：

- `third_party/superpoint_transformer/logs/paper_s3dis_5c_pretrain_nano/checkpoints/last.ckpt`

## 2. 目标域基线与迁移实验

### 2.1 无预训练基线

```bash
conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
  experiment=semantic/roughrooms_transfer_multitask \
  model.pretrained_ckpt_path=null \
  model.enable_direction_consistency_loss=false \
  model.enable_boundary_aware_semantic_loss=false \
  hydra.run.dir=logs/paper_roughrooms_baseline_no_pretrain
'
```

### 2.2 迁移基线

```bash
conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
  experiment=semantic/roughrooms_transfer_multitask \
  model.pretrained_ckpt_path=logs/paper_s3dis_5c_pretrain_nano/checkpoints/last.ckpt \
  model.enable_direction_consistency_loss=false \
  model.enable_boundary_aware_semantic_loss=false \
  hydra.run.dir=logs/paper_roughrooms_transfer_baseline
'
```

## 3. 消融实验

### 3.1 只加方向一致性约束

```bash
conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
  experiment=semantic/roughrooms_transfer_multitask \
  model.pretrained_ckpt_path=logs/paper_s3dis_5c_pretrain_nano/checkpoints/last.ckpt \
  model.enable_direction_consistency_loss=true \
  model.direction_consistency_loss_weight=0.1 \
  model.direction_consistency_boundary_threshold=0.2 \
  model.enable_boundary_aware_semantic_loss=false \
  hydra.run.dir=logs/paper_roughrooms_ablation_dc
'
```

### 3.2 只加边界语义感知

```bash
conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
  experiment=semantic/roughrooms_transfer_multitask \
  model.pretrained_ckpt_path=logs/paper_s3dis_5c_pretrain_nano/checkpoints/last.ckpt \
  model.enable_direction_consistency_loss=false \
  model.enable_boundary_aware_semantic_loss=true \
  model.boundary_aware_semantic_loss_weight=0.3 \
  model.boundary_aware_semantic_gamma=1.0 \
  hydra.run.dir=logs/paper_roughrooms_ablation_ba
'
```

### 3.3 两个都加

```bash
conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
  experiment=semantic/roughrooms_transfer_multitask \
  model.pretrained_ckpt_path=logs/paper_s3dis_5c_pretrain_nano/checkpoints/last.ckpt \
  model.enable_direction_consistency_loss=true \
  model.direction_consistency_loss_weight=0.1 \
  model.direction_consistency_boundary_threshold=0.2 \
  model.enable_boundary_aware_semantic_loss=true \
  model.boundary_aware_semantic_loss_weight=0.3 \
  model.boundary_aware_semantic_gamma=1.0 \
  hydra.run.dir=logs/paper_roughrooms_ablation_dc_ba
'
```

## 4. roughrooms 测试与可视化

### 4.1 对迁移基线做测试

```bash
conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/eval.py \
  experiment=semantic/roughrooms_transfer_multitask \
  ckpt_path=logs/paper_roughrooms_transfer_baseline/checkpoints/last.ckpt \
  model.track_test_idx=0 \
  hydra.run.dir=logs/paper_roughrooms_transfer_baseline_eval
'
```

### 4.2 对双创新模型做测试

```bash
conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/eval.py \
  experiment=semantic/roughrooms_transfer_multitask \
  ckpt_path=logs/paper_roughrooms_ablation_dc_ba/checkpoints/last.ckpt \
  model.track_test_idx=0 \
  hydra.run.dir=logs/paper_roughrooms_ablation_dc_ba_eval
'
```

### 4.3 导出 roughrooms 可视化

先把 `configs/roughrooms_transfer_visualize_latest.yaml` 里的 `prediction_h5` 和 `raw_room_dir` 改成你要看的结果，再执行：

```bash
conda run -n cloud python -m room_cloud visualize-official-spt --config configs/roughrooms_transfer_visualize_latest.yaml
```

## 5. S3DIS 测试与可视化

### 5.1 S3DIS 5类预训练模型测试

```bash
conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/eval.py \
  experiment=semantic/s3dis_room_5c_pretrain \
  datamodule.fold=5 \
  ckpt_path=logs/paper_s3dis_5c_pretrain_nano/checkpoints/last.ckpt \
  model.track_test_idx=0 \
  hydra.run.dir=logs/paper_s3dis_5c_pretrain_nano_eval
'
```

### 5.2 导出 S3DIS 可视化

先把 `configs/official_s3dis_visualize_example.yaml` 里的 `prediction_h5` 改成：

- `third_party/superpoint_transformer/logs/paper_s3dis_5c_pretrain_nano_eval/predictions/test/0/batch_0.h5`

再执行：

```bash
conda run -n cloud python -m room_cloud visualize-official-spt --config configs/official_s3dis_visualize_example.yaml
```

## 6. 几何规则基线

### 6.1 对整栋 LAS 跑几何规则分割

```bash
conda run -n cloud python -m room_cloud run --config configs/a1_right.yaml
```

## 7. 自有 LAS 推理

### 7.1 用训练好的 SPT 模型分割 `A1-右-整体.las`

先把 `configs/infer_official_spt_a1_right.yaml` 里的 `checkpoint_path` 改成你要测试的模型，例如：

- `third_party/superpoint_transformer/logs/paper_roughrooms_ablation_dc_ba/checkpoints/last.ckpt`

然后执行：

```bash
conda run -n cloud python -m room_cloud infer-official-spt-las --config configs/infer_official_spt_a1_right.yaml
```

## 8. 模型规模实验

### 8.1 SPT2

S3DIS 预训练：

```bash
conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
  experiment=semantic/s3dis_room_5c_pretrain_spt2 \
  datamodule.fold=5 \
  hydra.run.dir=logs/paper_s3dis_5c_pretrain_spt2
'
```

roughrooms 双创新迁移：

```bash
conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
  experiment=semantic/roughrooms_transfer_multitask_spt2 \
  model.pretrained_ckpt_path=logs/paper_s3dis_5c_pretrain_spt2/checkpoints/last.ckpt \
  model.enable_direction_consistency_loss=true \
  model.direction_consistency_loss_weight=0.1 \
  model.direction_consistency_boundary_threshold=0.2 \
  model.enable_boundary_aware_semantic_loss=true \
  model.boundary_aware_semantic_loss_weight=0.3 \
  model.boundary_aware_semantic_gamma=1.0 \
  hydra.run.dir=logs/paper_roughrooms_ablation_dc_ba_spt2
'
```

### 8.2 SPT3

S3DIS 预训练：

```bash
conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
  experiment=semantic/s3dis_room_5c_pretrain_spt3 \
  datamodule.fold=5 \
  hydra.run.dir=logs/paper_s3dis_5c_pretrain_spt3
'
```

roughrooms 双创新迁移：

```bash
conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
  experiment=semantic/roughrooms_transfer_multitask_spt3 \
  model.pretrained_ckpt_path=logs/paper_s3dis_5c_pretrain_spt3/checkpoints/last.ckpt \
  model.enable_direction_consistency_loss=true \
  model.direction_consistency_loss_weight=0.1 \
  model.direction_consistency_boundary_threshold=0.2 \
  model.enable_boundary_aware_semantic_loss=true \
  model.boundary_aware_semantic_loss_weight=0.3 \
  model.boundary_aware_semantic_gamma=1.0 \
  hydra.run.dir=logs/paper_roughrooms_ablation_dc_ba_spt3
'
```

## 9. 论文表格对应关系

- 表 4 几何规则对比：第 6 节 + 第 7 节结果
- 表 5 是否预训练：第 2.1 节 vs 第 2.2 节
- 表 6 消融试验：第 2.2 节、第 3.1 节、第 3.2 节、第 3.3 节
- 表 7 模型规模：第 2.2 节、第 8.1 节、第 8.2 节



```
1. S3DIS 5类预训练 spt2

conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
experiment=semantic/s3dis_room_5c_pretrain_spt2 \
datamodule.fold=5 \
hydra.run.dir=logs/paper_s3dis_5c_pretrain_spt2
'

2. roughrooms 迁移基线 spt2

conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
experiment=semantic/roughrooms_transfer_multitask_spt2 \
model.pretrained_ckpt_path=logs/paper_s3dis_5c_pretrain_spt2/checkpoints/last.ckpt \
model.enable_direction_consistency_loss=false \
model.enable_boundary_aware_semantic_loss=false \
model.enable_direction_guided_module=false \
model.enable_boundary_feature_modulation=false \
hydra.run.dir=logs/paper_roughrooms_transfer_baseline_spt2
'

测试：

conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/eval.py \
experiment=semantic/roughrooms_transfer_multitask_spt2 \
ckpt_path=logs/paper_roughrooms_transfer_baseline_spt2/checkpoints/last.ckpt \
model.enable_direction_consistency_loss=false \
model.enable_boundary_aware_semantic_loss=false \
model.enable_direction_guided_module=false \
model.enable_boundary_feature_modulation=false \
model.track_test_idx=0 \
hydra.run.dir=logs/paper_roughrooms_transfer_baseline_spt2_eval
'

3. roughrooms 损失创新版 spt2

conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
experiment=semantic/roughrooms_transfer_multitask_spt2 \
model.pretrained_ckpt_path=logs/paper_s3dis_5c_pretrain_spt2/checkpoints/last.ckpt \
model.enable_direction_consistency_loss=true \
model.direction_consistency_loss_weight=0.1 \
model.direction_consistency_boundary_threshold=0.2 \
model.enable_boundary_aware_semantic_loss=true \
model.boundary_aware_semantic_loss_weight=0.3 \
model.boundary_aware_semantic_gamma=1.0 \
model.enable_direction_guided_module=false \
model.enable_boundary_feature_modulation=false \
hydra.run.dir=logs/paper_roughrooms_ablation_dc_ba_spt2
'

测试：

conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/eval.py \
experiment=semantic/roughrooms_transfer_multitask_spt2 \
ckpt_path=logs/paper_roughrooms_ablation_dc_ba_spt2/checkpoints/last.ckpt \
model.enable_direction_consistency_loss=true \
model.direction_consistency_loss_weight=0.1 \
model.direction_consistency_boundary_threshold=0.2 \
model.enable_boundary_aware_semantic_loss=true \
model.boundary_aware_semantic_loss_weight=0.3 \
model.boundary_aware_semantic_gamma=1.0 \
model.enable_direction_guided_module=false \
model.enable_boundary_feature_modulation=false \
model.track_test_idx=0 \
hydra.run.dir=logs/paper_roughrooms_ablation_dc_ba_spt2_eval
'

4. roughrooms 结构模块版 spt2

conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
experiment=semantic/roughrooms_transfer_multitask_spt2 \
model.pretrained_ckpt_path=logs/paper_s3dis_5c_pretrain_spt2/checkpoints/last.ckpt \
model.enable_direction_consistency_loss=true \
model.direction_consistency_loss_weight=0.1 \
model.direction_consistency_boundary_threshold=0.2 \
model.enable_boundary_aware_semantic_loss=true \
model.boundary_aware_semantic_loss_weight=0.3 \
model.boundary_aware_semantic_gamma=1.0 \
model.enable_direction_guided_module=true \
model.enable_boundary_feature_modulation=true \
hydra.run.dir=logs/paper_roughrooms_struct_dc_ba_spt2
'

测试：

conda run -n cloud bash -lc '
cd /home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/eval.py \
model.enable_direction_consistency_loss=true \
model.direction_consistency_loss_weight=0.1 \
model.direction_consistency_boundary_threshold=0.2 \
model.enable_boundary_aware_semantic_loss=true \
model.boundary_aware_semantic_loss_weight=0.3 \
model.boundary_aware_semantic_gamma=1.0 \
model.enable_direction_guided_module=true \
model.enable_boundary_feature_modulation=true \
model.track_test_idx=0 \
hydra.run.dir=logs/paper_roughrooms_struct_dc_ba_spt2_eval
```

