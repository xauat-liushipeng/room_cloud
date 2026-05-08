# room_cloud

当前仓库保留两条主线：

- 几何基线：`LAS -> 几何分割 -> 墙面/方向/边界导出`
- 官方 `SPT`：`S3DIS 5类预训练 -> roughrooms 迁移训练 -> S3DIS 测试 -> 自有 LAS 推理`

论文主线建议直接使用 `SPT`。

## 环境

默认使用现有 `cloud` 环境。

安装当前项目：

```bash
conda run -n cloud pip install -e .
```

## 数据准备

### 1. 准备 roughrooms

```bash
conda run -n cloud python -m room_cloud prepare-official-spt-data --config configs/official_spt_data.yaml
```

### 2. 准备 S3DIS

```bash
conda run -n cloud python -m room_cloud prepare-official-s3dis-data --config configs/official_s3dis_data.yaml
```

## 模型尺寸

当前可选 3 个尺寸：

- `nano`
- `spt2`
- `spt3`

对应实验名：

- `semantic/s3dis_room_5c_pretrain`
- `semantic/s3dis_room_5c_pretrain_spt2`
- `semantic/s3dis_room_5c_pretrain_spt3`
- `semantic/roughrooms_transfer_multitask`
- `semantic/roughrooms_transfer_multitask_spt2`
- `semantic/roughrooms_transfer_multitask_spt3`

`S3DIS` 预训练和 `roughrooms` 迁移必须使用同一尺寸。

## 训练

### 1. S3DIS 5类预训练

5 类标签为：

- `other`
- `floor`
- `ceiling`
- `wall`
- `opening`

默认 `nano`：

```bash
conda run -n cloud bash -lc '
cd third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
  experiment=semantic/s3dis_room_5c_pretrain \
  datamodule.fold=5 \
  hydra.run.dir=logs/s3dis_room_5c_fold5
'
```

更大模型只改 `experiment`：

```bash
experiment=semantic/s3dis_room_5c_pretrain_spt2
experiment=semantic/s3dis_room_5c_pretrain_spt3
```

### 2. roughrooms 迁移训练

默认 `nano`：

```bash
conda run -n cloud bash -lc '
cd third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
  experiment=semantic/roughrooms_transfer_multitask \
  model.pretrained_ckpt_path=logs/s3dis_room_5c_fold5/checkpoints/last.ckpt \
  model.enable_direction_consistency_loss=true \
  model.direction_consistency_loss_weight=0.1 \
  model.direction_consistency_boundary_threshold=0.2 \
  model.enable_boundary_aware_semantic_loss=true \
  model.boundary_aware_semantic_loss_weight=0.3 \
  model.boundary_aware_semantic_gamma=1.0 \
  hydra.run.dir=logs/roughrooms_transfer_multitask
'
```

更大模型只改 `experiment`，并把 `pretrained_ckpt_path` 指向同尺寸的 `S3DIS` checkpoint：

```bash
experiment=semantic/roughrooms_transfer_multitask_spt2
experiment=semantic/roughrooms_transfer_multitask_spt3
```

如果暂时不用两个创新点，把这两个开关设成 `false`：

- `model.enable_direction_consistency_loss=false`
- `model.enable_boundary_aware_semantic_loss=false`

## 训练后 S3DIS 测试

先把一个 `test batch` 落成 `H5`：

```bash
conda run -n cloud bash -lc '
cd third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/eval.py \
  experiment=semantic/s3dis_room_5c_pretrain \
  datamodule.fold=5 \
  ckpt_path=logs/s3dis_room_5c_fold5/checkpoints/last.ckpt \
  model.track_test_idx=0 \
  hydra.run.dir=logs/s3dis_room_5c_fold5_eval_track0
'
```

再导出可视化：

```bash
conda run -n cloud python -m room_cloud visualize-official-spt --config configs/official_s3dis_visualize_example.yaml
```

如果 `eval` 输出目录不同，改 [official_s3dis_visualize_example.yaml](/home/liushipeng/Desktop/room_cloud/configs/official_s3dis_visualize_example.yaml:1) 里的 `prediction_h5`。

## 我的数据测试

对 `data/A1-右-整体.las` 直接跑官方 `SPT` 推理：

```bash
conda run -n cloud python -m room_cloud infer-official-spt-las --config configs/infer_official_spt_a1_right.yaml
```

配置文件：

- [infer_official_spt_a1_right.yaml](/home/liushipeng/Desktop/room_cloud/configs/infer_official_spt_a1_right.yaml:1)

输出目录：

- [outputs/a1_right_official_spt](/home/liushipeng/Desktop/room_cloud/outputs/a1_right_official_spt:1)

重点看：

- `*_official_spt_segmentation.npz`
- `*_official_spt_semantic.ply`
- `*_official_spt_direction.ply`
- `*_official_spt_fullres.html`

## 几何基线

```bash
conda run -n cloud python -m room_cloud run --config configs/a1_right.yaml
```
