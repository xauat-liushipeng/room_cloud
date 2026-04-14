# room_cloud

依据 [毛坯居民房点云按方向分割的研究与实验设计.pdf](./毛坯居民房点云按方向分割的研究与实验设计.pdf) 实现的从零起步代码。当前版本优先落地论文中推荐的最小可行闭环：

`LAS -> 预处理 -> 法向估计 -> 结构语义分割 -> 墙面平面实例化 -> 方向离散 -> 边界提取 -> BIM对齐评估(可选)`

并在此基础上补充了一个可运行的 `SPT` 路线：

`几何伪标签 -> 超点构图 -> Superpoint Transformer 训练 -> SPT 推理 -> 墙面实例化`

## 1. 已实现内容

- `BIM-free` 主链
  - 读取 `LAS`
  - 体素降采样、随机限点、统计离群点过滤
  - Open3D 法向估计
  - 基于法向与高度的 `floor / ceiling / wall / opening / other` 几何分割
  - 基于墙面法向直方图的 Manhattan 主方向估计
  - 墙面方向四分箱 `(+X, +Y, -X, -Y)`
  - 墙点迭代 RANSAC 平面提取
  - 平面内 DBSCAN 连通性拆分，得到独立墙面实例
  - 基于邻域异类比例的边界分数
- `BIM` 可选模块
  - 读取当前目录 `十层土建模型/十层土建模型.fbx`
  - 点云到 BIM mesh 的中心对齐 + ICP 对齐
  - 输出 `fitness` 与 `inlier_rmse`
- 评估与导出
  - 导出全分辨率 `npz`
  - 导出按语义/方向着色的 `ply`
  - 导出 `json` 报告
  - 可用当前目录下拆房间 `txt` 标注做语义评估

## 2. 目录结构

```text
room_cloud/
├── configs/
│   ├── default.yaml
│   ├── a1_left.yaml
│   └── a1_right.yaml
├── room_cloud/
│   ├── bim.py
│   ├── boundary.py
│   ├── cli.py
│   ├── config.py
│   ├── constants.py
│   ├── evaluation.py
│   ├── geometry.py
│   ├── io.py
│   ├── pipeline.py
│   └── segmentation.py
├── outputs/
├── pyproject.toml
└── README.md
```

## 3. 环境

你已经提供了 `cloud` 环境。当前代码依赖：

- `numpy`
- `scipy`
- `scikit-learn`
- `laspy`
- `open3d`
- `pyyaml`

如需安装本项目为可执行包：

```bash
conda run -n cloud pip install -e .
```

## 4. 运行方式

左侧整栋：

```bash
conda run -n cloud python -m room_cloud run --config configs/a1_left.yaml
```

右侧整栋：

```bash
conda run -n cloud python -m room_cloud run --config configs/a1_right.yaml
```

只跑默认配置：

```bash
conda run -n cloud python -m room_cloud run --config configs/default.yaml
```

## 5. 输出文件

每次运行会在配置指定的 `output_dir` 生成：

- `*_segmentation.npz`
  - `xyz`
  - `rgb`
  - `semantic_labels`
  - `semantic_confidence`
  - `direction_labels`
  - `instance_labels`
  - `boundary_scores`
- `*_semantic.ply`
- `*_direction.ply`
- `*_report.json`
- `*_aligned_to_bim.npz`（仅在 `run_alignment: true` 时生成）

## 6. 当前实现与论文路线的对应关系

### 已完成

- 论文推荐的 `BIM-free` 最小闭环
- 方向先验驱动的墙面分割
- 墙面独立面实例化
- 边界显式输出
- BIM mesh 对齐验收入口
- 基于超点图的 `SPT` 风格语义/方向/边界联合训练入口
- 从几何伪标签 `npz` 自动生成 `SPT` 训练数据
- `SPT` 推理后继续做墙面独立面提取

### 暂未完成

- 官方仓库版 `SPT` 依赖完全复现
- ScanNet / S3DIS 公开数据预训练
- PTv3 teacher 蒸馏
- IFC 语义级投影伪标签
- CRFConv 细化
- 统计显著性检验和完整论文图表自动生成

## 7. 下一步建议

如果你要继续按 PDF 的论文方案推进，建议下一阶段按这个顺序扩展：

1. 用当前几何管线批量生成 `wall instance + direction` 伪标签。
2. 运行 `prepare-spt` 生成超点训练集。
3. 运行 `train-spt` 做私有伪标签微调。
4. 运行 `infer-spt` 输出 SPT 分割与墙面实例。
5. 在当前边界分数基础上，补 `Boundary Head + CRFConv`。
6. 再把 `IFC` 解析接进来，做 BIM-only / BIM-free 对照实验。

## 8. SPT 工作流

### 8.1 生成 SPT 训练数据

```bash
conda run -n cloud python -m room_cloud prepare-spt --config configs/spt_prepare.yaml
```

### 8.2 训练 SPT

```bash
conda run -n cloud python -m room_cloud train-spt --config configs/spt_train.yaml
```

### 8.3 用 SPT 推理

```bash
conda run -n cloud python -m room_cloud infer-spt --config configs/spt_infer_left.yaml
conda run -n cloud python -m room_cloud infer-spt --config configs/spt_infer_right.yaml
```

## 9. 官方 SPT 工作流

当前仓库已经把官方 `SPT` 接到了你的房间级 `txt` 标注数据上，并在 `cloud` 环境完成了 `预处理 -> 1 epoch smoke train -> val/test -> ckpt` 验证。

### 9.1 生成官方 SPT raw 数据目录

```bash
conda run -n cloud python -m room_cloud prepare-official-spt-data --config configs/official_spt_data.yaml
```

生成目录：

- `third_party/superpoint_transformer/data/roughrooms/raw/left/...`
- `third_party/superpoint_transformer/data/roughrooms/raw/right/...`

### 9.2 官方 SPT smoke test

```bash
conda run -n cloud bash -lc '
cd third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
  experiment=semantic/roughrooms_nano \
  debug=limit \
  trainer.max_epochs=1 \
  trainer.limit_train_batches=1 \
  trainer.limit_val_batches=1 \
  trainer.limit_test_batches=1 \
  hydra.run.dir=logs/roughrooms_smoke
'
```

本次已跑通的 smoke 结果在：

- [config_tree.log](/home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer/logs/roughrooms_smoke/config_tree.log)
- [epoch=0-step=1.ckpt](/home/liushipeng/Desktop/room_cloud/third_party/superpoint_transformer/logs/roughrooms_smoke/checkpoints/epoch=0-step=1.ckpt)

### 9.3 官方 SPT 正式训练

```bash
conda run -n cloud bash -lc '
cd third_party/superpoint_transformer
export MPLCONFIGDIR=/tmp/matplotlib
export SPT_PREPROCESS_DEVICE=cpu
python src/train.py \
  experiment=semantic/roughrooms_nano \
  hydra.run.dir=logs/roughrooms_nano
'
```

说明：

- 当前机器没有可用 `NVIDIA driver`，所以这里默认走 `CPU` 版官方 `SPT`。
- 为了让官方代码在 `CPU` 环境可运行，已经补了 `FRNN` 邻域搜索回退、`CutPursuitPartition` 的非 `CUDA` 设备分支，以及 `roughrooms` 数据集适配。
