# LimiX 使用指南

> **适用场景**：在一台全新机器上，从零开始部署和使用 LimiX（极数）结构化数据通用大模型。
>
> **最后更新**：2026-02-12 | **官方仓库同步状态**：✅ 已同步至最新版本（commit `bba5448`，2025-12-18）

---

## 目录

1. [项目简介](#1-项目简介)
2. [硬件 & 系统要求](#2-硬件--系统要求)
3. [环境安装](#3-环境安装)
   - [方式一：Docker（推荐，GPU 环境）](#方式一docker推荐gpu-环境)
   - [方式二：手动安装（CPU/GPU 通用）](#方式二手动安装cpugpu-通用)
4. [下载预训练模型](#4-下载预训练模型)
5. [快速开始](#5-快速开始)
   - [分类任务（Classification）](#51-分类任务classification)
   - [回归任务（Regression）](#52-回归任务regression)
   - [缺失值插补（Missing Value Imputation）](#53-缺失值插补missing-value-imputation)
6. [配置文件详解](#6-配置文件详解)
7. [高级功能](#7-高级功能)
   - [样本检索增强（Retrieval Ensemble）](#71-样本检索增强retrieval-ensemble)
   - [Optuna 超参搜索](#72-optuna-超参搜索)
   - [分布式多 GPU 推理](#73-分布式多-gpu-推理)
   - [批量数据集评估](#74-批量数据集评估)
8. [常见问题 & 注意事项](#8-常见问题--注意事项)
9. [项目结构](#9-项目结构)
10. [参考链接](#10-参考链接)

---

## 1. 项目简介

**LimiX（极数）** 是由 StableAI 团队开发的结构化数据大模型（LDM, Large Data Model），基于专为表格数据优化的 Transformer 架构。它能够用 **一个预训练模型** 统一处理多种表格数据任务，在小样本场景下性能显著优于 XGBoost 等传统方法。

### 支持的任务

| 任务 | 说明 | 推荐模型 |
|------|------|----------|
| **分类** (Classification) | 二分类/多分类 | LimiX-16M 或 LimiX-2M |
| **回归** (Regression) | 连续值预测 | LimiX-16M 或 LimiX-2M |
| **缺失值插补** (MVI) | 自动补全数据中的缺失值 | **仅 LimiX-16M** |
| **特征选择** | 通过注意力分数排序特征重要性 | LimiX-16M 或 LimiX-2M |
| **样本检索** | 检索最相关训练样本增强预测 | LimiX-16M 或 LimiX-2M |

### 模型版本

| 模型 | 参数量 | 特点 | HuggingFace |
|------|--------|------|-------------|
| **LimiX-16M** | 16M | 功能完整，支持全部任务 | [`stableai-org/LimiX-16M`](https://huggingface.co/stableai-org/LimiX-16M) |
| **LimiX-2M** | 2M | 更快、显存更低，不支持 MVI | [`stableai-org/LimiX-2M`](https://huggingface.co/stableai-org/LimiX-2M) |

### 适用范围

| 条件 | 说明 |
|------|------|
| **推荐样本量** | < 50,000 |
| **推荐特征数** | < 10,000 |
| **最佳场景** | 小样本表格数据，少量标注数据 |
| **不适用** | 样本量极大时（> 100K），建议用 XGBoost/LightGBM |

---

## 2. 硬件 & 系统要求

| 组件 | 最低要求 | 推荐配置 |
|------|---------|---------|
| **操作系统** | Linux (Ubuntu 22.04+) / macOS | Linux + CUDA |
| **Python** | 3.12.x | 3.12.7 |
| **PyTorch** | 2.7.1 | 2.7.1 + CUDA 12.2 |
| **GPU** | 无（CPU 可用，但功能受限） | NVIDIA RTX 4090 或更高 |
| **显存** | - | ≥ 8GB（16M 模型 + retrieval） |
| **内存** | ≥ 8GB | ≥ 16GB |
| **磁盘** | ≥ 1GB（代码 + 模型） | ≥ 2GB |

> **重要**：
> - **CPU 模式** 可用于分类和回归任务，但 **不支持 retrieval 配置**
> - **MVI 任务** + **Retrieval 增强** 需要 GPU
> - macOS 可在 CPU 模式下运行（无需 CUDA）

---

## 3. 环境安装

### 方式一：Docker（推荐，GPU 环境）

> 适用于有 NVIDIA GPU + Docker 的 Linux 服务器。

```bash
# 1. 下载项目
git clone https://github.com/limix-ldm/LimiX.git
cd LimiX

# 2. 下载 Flash Attention wheel（必须先下载到项目根目录）
wget -O flash_attn-2.8.0.post2+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl \
  https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.0.post2/flash_attn-2.8.0.post2+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl

# 3. 构建 Docker 镜像
docker build --network=host -t limix/infe:v1 \
  --build-arg FROM_IMAGES=nvidia/cuda:12.2.0-base-ubuntu22.04 \
  -f Dockerfile .

# 4. 启动容器（挂载项目目录）
docker run -it --gpus all -v $(pwd):/workspace limix/infe:v1

# 5. 容器内进入项目目录
cd /workspace
```

### 方式二：手动安装（CPU/GPU 通用）

> 适用于 macOS / Linux 或无需 Docker 的场景。

```bash
# 1. 下载项目
git clone https://github.com/limix-ldm/LimiX.git
cd LimiX

# 2. 创建 Python 虚拟环境
python3.12 -m venv .venv
source .venv/bin/activate

# 3. 安装 PyTorch（根据你的硬件选择）
# --- GPU 版本（CUDA 12.x）---
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1

# --- CPU 版本（macOS / 无 GPU）---
pip install torch torchvision torchaudio

# 4. （仅 GPU）安装 Flash Attention
wget -O flash_attn.whl \
  https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.0.post2/flash_attn-2.8.0.post2+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
pip install flash_attn.whl

# 5. 安装其他依赖
pip install scikit-learn einops huggingface-hub matplotlib networkx \
  numpy pandas scipy tqdm typing_extensions xgboost kditransform hyperopt

# 6. （可选）安装 Optuna（超参搜索需要）
pip install optuna
```

#### macOS 用户特别说明

macOS 不支持 CUDA 和 Flash Attention，但可以在 **CPU 模式** 下使用 LimiX：

```bash
# macOS 简化安装
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision torchaudio
pip install scikit-learn einops huggingface-hub pandas numpy scipy tqdm kditransform hyperopt
```

> macOS CPU 模式的限制：
> - ❌ 不支持 retrieval 配置（样本检索）
> - ❌ 不支持 Flash Attention（自动回退到标准 Attention）
> - ✅ 支持分类和回归任务（使用 noretrieval 配置）
> - ✅ 支持 MVI 缺失值插补

---

## 4. 下载预训练模型

LimiX 的预训练权重托管在 HuggingFace 上，**首次运行时会自动下载**，也可以提前手动下载。

### 方式一：代码自动下载（推荐）

```python
from huggingface_hub import hf_hub_download

# 下载 16M 模型（推荐，功能完整）
model_path = hf_hub_download(
    repo_id="stableai-org/LimiX-16M",
    filename="LimiX-16M.ckpt",
    local_dir="./cache"
)
print(f"模型已下载到: {model_path}")

# 或下载 2M 模型（更快、显存更低，不支持 MVI）
model_path_2m = hf_hub_download(
    repo_id="stableai-org/LimiX-2M",
    filename="LimiX-2M.ckpt",
    local_dir="./cache"
)
```

### 方式二：命令行手动下载

```bash
# 需要先安装 huggingface-hub CLI
pip install huggingface-hub

# 下载 16M 模型
huggingface-cli download stableai-org/LimiX-16M LimiX-16M.ckpt --local-dir ./cache

# 下载 2M 模型
huggingface-cli download stableai-org/LimiX-2M LimiX-2M.ckpt --local-dir ./cache
```

### 方式三：浏览器直接下载

访问以下链接手动下载，放到项目 `cache/` 目录下：
- **LimiX-16M**: https://huggingface.co/stableai-org/LimiX-16M/tree/main
- **LimiX-2M**: https://huggingface.co/stableai-org/LimiX-2M/tree/main

> **网络问题？** 如在国内访问 HuggingFace 有困难，可设置镜像：
> ```bash
> export HF_ENDPOINT=https://hf-mirror.com
> ```

---

## 5. 快速开始

### ⚠️ 前置步骤（所有任务都需要）

LimiX 内部使用了分布式训练框架的初始化逻辑，**即使单卡/CPU 推理也必须设置以下环境变量**：

```python
import os
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29500")
```

### 5.1 分类任务（Classification）

```python
import os, sys, torch, numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from huggingface_hub import hf_hub_download

# ① 设置分布式环境变量（必须）
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29500")

# ② 导入 LimiX
sys.path.insert(0, os.path.abspath("."))
from inference.predictor import LimiXPredictor

# ③ 准备数据
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42
)

# ④ 下载模型
model_path = hf_hub_download(
    repo_id="stableai-org/LimiX-16M",
    filename="LimiX-16M.ckpt",
    local_dir="./cache"
)

# ⑤ 创建预测器（自动选择配置）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = ("config/cls_default_16M_retrieval.json" if device.type == "cuda"
          else "config/cls_default_noretrieval.json")

clf = LimiXPredictor(
    device=device,
    model_path=model_path,
    inference_config=config
)

# ⑥ 推理 → 返回 np.ndarray [n_test, n_classes] 概率矩阵
prediction = clf.predict(X_train, y_train, X_test, task_type="Classification")

# ⑦ 评估
auc = roc_auc_score(y_test, prediction[:, 1])
acc = accuracy_score(y_test, np.argmax(prediction, axis=1))
print(f"AUC: {auc:.4f}, Accuracy: {acc:.4f}")
# 预期输出: AUC ≈ 0.999, Accuracy ≈ 0.98
```

### 5.2 回归任务（Regression）

> **⚠️ 关键**：回归任务的目标变量 `y_train` 必须做 **Z-score 标准化** 后再传入模型！

```python
import os, sys, torch, numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, root_mean_squared_error
from huggingface_hub import hf_hub_download

os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29500")

sys.path.insert(0, os.path.abspath("."))
from inference.predictor import LimiXPredictor

# ① 准备数据
X, y = fetch_california_housing(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

# ② ★ 关键步骤: 标签 Z-score 标准化
y_mean, y_std = y_train.mean(), y_train.std()
y_train_norm = (y_train - y_mean) / y_std

# ③ 下载模型 & 创建预测器
model_path = hf_hub_download(
    repo_id="stableai-org/LimiX-16M",
    filename="LimiX-16M.ckpt",
    local_dir="./cache"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = ("config/reg_default_16M_retrieval.json" if device.type == "cuda"
          else "config/reg_default_noretrieval.json")

model = LimiXPredictor(
    device=device,
    model_path=model_path,
    inference_config=config
)

# ④ 推理 → 返回 torch.Tensor（标准化尺度）
y_pred = model.predict(X_train, y_train_norm, X_test, task_type="Regression")

# ⑤ ★ 后处理: Tensor → numpy，再反标准化
y_pred_np = y_pred.cpu().numpy()
y_pred_orig = y_pred_np * y_std + y_mean  # 还原原始尺度

# ⑥ 评估
rmse = root_mean_squared_error(y_test, y_pred_orig)
r2 = r2_score(y_test, y_pred_orig)
print(f"RMSE: {rmse:.4f}, R²: {r2:.4f}")
# 预期输出: R² ≈ 0.83, RMSE ≈ 0.47
```

### 5.3 缺失值插补（Missing Value Imputation）

> **注意**：MVI 仅支持 **LimiX-16M** 模型 + `reg_default_noretrieval_MVI.json` 配置。

```python
import os, sys, torch, numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from huggingface_hub import hf_hub_download

os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29500")

sys.path.insert(0, os.path.abspath("."))
from inference.predictor import LimiXPredictor

# ① 数据准备 + MinMaxScaler 归一化（MVI 需要）
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

scaler = MinMaxScaler()
le = LabelEncoder()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)
y_train = le.fit_transform(y_train).astype(np.int64)

# ② 人工注入 30% 缺失值（模拟真实场景）
rng = np.random.default_rng(42)
mask = rng.random(X_test.shape) < 0.3
X_test_original = X_test.copy()
X_test[mask] = np.nan

# ③ 加载模型（MVI 必须设置 mask_prediction=True）
model_path = hf_hub_download(
    repo_id="stableai-org/LimiX-16M",
    filename="LimiX-16M.ckpt",
    local_dir="./cache"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LimiXPredictor(
    device=device,
    model_path=model_path,
    mask_prediction=True,  # ★ 必须设置为 True
    inference_config="config/reg_default_noretrieval_MVI.json",
)

# ④ 推理 → 返回 (预测值, 重构特征矩阵)
y_pred, reconstructed_X = model.predict(
    X_train, y_train, X_test, task_type="Regression"
)

# ⑤ 提取重构的测试集部分
X_imputed = reconstructed_X[-X_test.shape[0]:].astype(np.float32)

# ⑥ 评估：仅在被遮蔽的位置比较
errors = X_imputed[mask] - X_test_original[mask]
rmse = np.sqrt(np.mean(errors ** 2))
print(f"MVI RMSE: {rmse:.4f}")
# 预期输出: RMSE ≈ 0.055
```

---

## 6. 配置文件详解

LimiX 使用 JSON 配置文件定义推理管线（pipeline），每个配置文件包含多条管线，最终对所有管线做 **ensemble 平均**。

### 配置文件一览

| 配置文件 | 任务 | 检索 | 适用设备 | 管线数 |
|---------|------|------|---------|--------|
| `cls_default_noretrieval.json` | 分类 | ❌ | CPU / GPU | 4 |
| `cls_default_16M_retrieval.json` | 分类 | ✅ | **仅 GPU** | 4 |
| `cls_default_2M_retrieval.json` | 分类 | ✅ | **仅 GPU** | 4 |
| `reg_default_noretrieval.json` | 回归 | ❌ | CPU / GPU | 9 |
| `reg_default_16M_retrieval.json` | 回归 | ✅ | **仅 GPU** | 8 |
| `reg_default_2M_retrieval.json` | 回归 | ✅ | **仅 GPU** | 8 |
| `reg_default_noretrieval_MVI.json` | MVI | ❌ | CPU / GPU | 8 |

### 如何选择配置

```
你有 GPU 吗？
├── 是 → 使用 retrieval 配置（精度更高）
│   ├── 16M 模型 → *_16M_retrieval.json
│   └── 2M 模型  → *_2M_retrieval.json
└── 否 → 使用 noretrieval 配置（CPU 兼容）
    └── *_noretrieval.json
```

### 运行时切换配置

```python
# 无需重建模型，直接切换配置
predictor.set_inference_config(
    inference_config="config/cls_default_noretrieval.json",
    softmax_temperature=0.8,  # 可选：更新温度
    seed=42,                  # 可选：更新随机种子
)
```

---

## 7. 高级功能

### 7.1 样本检索增强（Retrieval Ensemble）

> **要求**：NVIDIA RTX 4090 或更高的 GPU。

检索模式通过注意力机制自动选择与测试样本最相关的训练样本，显著提升预测精度。

```python
# 只需使用 retrieval 配置即可自动启用
clf = LimiXPredictor(
    device=torch.device("cuda"),
    model_path=model_path,
    inference_config="config/cls_default_16M_retrieval.json",
)
prediction = clf.predict(X_train, y_train, X_test, task_type="Classification")
```

### 7.2 Optuna 超参搜索

自动搜索最优的检索参数配置：

```python
# 安装: pip install optuna
from retrieval_extension.retrieval_search_space.inference_search import RetrievalSearchHyperparameters

searcher = RetrievalSearchHyperparameters(
    args=dict(device_id=0, model_path=model_path),
    trainX=X_train, trainy=y_train,
    testX=X_test, testy=y_test,
)

best_config, best_score = searcher.search(
    n_trials=10,
    metric="AUC",           # 可选: "AUC", "accuracy", "f1"
    inference_config="config/cls_default_16M_retrieval.json",
    task_type="cls",         # "cls" 或 "reg"
)
print(f"最佳配置: {best_config}")
print(f"最佳得分: {best_score}")
```

### 7.3 分布式多 GPU 推理

利用多张 GPU 加速推理（使用 PyTorch 的 `torchrun`）：

```bash
# 分类任务 - 8 卡分布式
torchrun --nproc_per_node=8 inference_classifier.py \
    --save_name my_cls_result \
    --inference_config_path config/cls_default_16M_retrieval.json \
    --data_dir ./data \
    --inference_with_DDP

# 回归任务 - 8 卡分布式
torchrun --nproc_per_node=8 inference_regression.py \
    --save_name my_reg_result \
    --inference_config_path config/reg_default_16M_retrieval.json \
    --data_dir ./data \
    --inference_with_DDP
```

### 7.4 批量数据集评估

遍历目录下所有数据集进行批量评估：

```bash
# 分类批量评估
python inference_classifier.py \
    --data_dir ./cache/bcco_cls \
    --inference_config_path config/cls_default_16M_retrieval.json \
    --save_name cls_benchmark --debug

# 回归批量评估
python inference_regression.py \
    --data_dir ./cache/bcco_reg \
    --inference_config_path config/reg_default_16M_retrieval.json \
    --save_name reg_benchmark --debug
```

---

## 8. 常见问题 & 注意事项

### ✅ 必须做的

| # | 事项 | 说明 |
|---|------|------|
| 1 | **设置分布式环境变量** | 即使单卡/CPU 也需要设置 `RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT` |
| 2 | **回归 y 做 Z-score 标准化** | `y_norm = (y - y.mean()) / y.std()`，传标准化后的值 |
| 3 | **回归结果转 numpy** | 回归返回 `torch.Tensor`，需 `.cpu().numpy()` 转换；分类已是 `np.ndarray` |
| 4 | **MVI 设 `mask_prediction=True`** | 否则不会返回重构特征 |
| 5 | **MVI 数据做 MinMaxScaler** | 特征需要归一化到 [0, 1] |

### ❌ 不能做的

| # | 事项 | 后果 |
|---|------|------|
| 1 | CPU 使用 retrieval 配置 | 直接报错 `ValueError` |
| 2 | LimiX-2M 做 MVI | 不支持，只有 16M 支持 |
| 3 | CPU 跑大数据集全量回归 | 9 管线 × 20K 样本 ≈ 数分钟，性能差 |
| 4 | 回归不标准化 y | 精度大幅下降 |

### 🔧 常见报错

| 报错 | 原因 | 解决方案 |
|------|------|---------|
| `RuntimeError: distributed not initialized` | 未设置分布式环境变量 | 添加 `os.environ.setdefault(...)` |
| `ValueError: CPU does not support retrieval` | CPU 模式使用了 retrieval 配置 | 改用 `*_noretrieval.json` |
| `ModuleNotFoundError: flash_attn` | 未安装 Flash Attention | GPU: 安装 wheel；CPU: 忽略（自动回退） |
| `FileNotFoundError: *.ckpt` | 模型未下载 | 运行 `hf_hub_download(...)` |
| HuggingFace 下载超时 | 国内网络问题 | 设置 `HF_ENDPOINT=https://hf-mirror.com` |

### ⚡ 性能建议

| 场景 | 建议 |
|------|------|
| **追求精度** | GPU + retrieval 配置 |
| **追求速度** | noretrieval 配置，速度快 5-10 倍 |
| **显存不足** | 用 LimiX-2M 替代 16M，或用 noretrieval 配置 |
| **CPU 推理** | 使用 noretrieval 配置 + 数据子采样 |

### 返回值类型速查

| 模式 | `task_type` | `mask_prediction` | 返回类型 | 返回形状 |
|------|-------------|-------------------|----------|----------|
| 分类 | Classification | False | `np.ndarray` | `[n_test, n_classes]` |
| 分类+MVI | Classification | True | `(np.ndarray, np.ndarray)` | 概率 + 重构特征 |
| 回归 | Regression | False | `torch.Tensor` | `[n_test]` |
| 回归+MVI | Regression | True | `(torch.Tensor, np.ndarray)` | 预测值 + 重构特征 |

---

## 9. 项目结构

```
LimiX/
├── cache/                           # 模型缓存（自动下载到此处）
│   ├── LimiX-16M.ckpt              # 16M 预训练权重
│   └── LimiX-2M.ckpt               # 2M 预训练权重
├── config/                          # 推理配置文件
│   ├── cls_default_noretrieval.json # 分类 - 无检索
│   ├── cls_default_16M_retrieval.json # 分类 - 16M 检索
│   ├── cls_default_2M_retrieval.json  # 分类 - 2M 检索
│   ├── reg_default_noretrieval.json # 回归 - 无检索
│   ├── reg_default_16M_retrieval.json # 回归 - 16M 检索
│   ├── reg_default_2M_retrieval.json  # 回归 - 2M 检索
│   └── reg_default_noretrieval_MVI.json # MVI 专用
├── inference/                       # 推理核心模块
│   ├── predictor.py                # LimiXPredictor 类（主入口）
│   ├── inference_method.py         # 检索/注意力推理实现
│   └── preprocess.py              # 数据预处理管线
├── model/                          # Transformer 模型定义
│   ├── transformer.py
│   ├── layer.py
│   └── encoders.py
├── utils/                          # 工具函数
│   ├── data_utils.py
│   ├── inference_utils.py
│   ├── retrieval_utils.py
│   ├── loading.py
│   └── utils.py
├── retrieval_extension/            # 超参搜索
│   └── retrieval_search_space/
├── examples/                       # 官方示例脚本
│   ├── demo_classification.py
│   ├── demo_regression.py
│   └── demo_missing_value_imputation.py
├── benchmark_list/                 # 基准测试数据集列表
├── doc/                            # 文档图片
├── inference_classifier.py         # 分类批量评估 / 分布式推理
├── inference_regression.py         # 回归批量评估 / 分布式推理
├── Dockerfile                      # Docker 镜像构建文件
├── environment.yml                 # Conda 环境文件
├── README.md                       # 英文 README
├── README_cn.md                    # 中文 README
├── USAGE_GUIDE.md                  # 本使用指南
└── LimiX_Technical_Report.pdf      # 技术报告
```

---

## 10. 参考链接

| 资源 | 链接 |
|------|------|
| **GitHub 官方仓库** | https://github.com/limix-ldm/LimiX |
| **技术报告 (arXiv)** | https://arxiv.org/abs/2509.03505 |
| **LimiX-16M 模型** | https://huggingface.co/stableai-org/LimiX-16M |
| **LimiX-2M 模型** | https://huggingface.co/stableai-org/LimiX-2M |
| **官方文档站** | https://www.limix.ai/doc/ |
| **分类基准数据集** | https://huggingface.co/datasets/stableai-org/bcco_cls |
| **回归基准数据集** | https://huggingface.co/datasets/stableai-org/bcco_reg |

---

> **关于因果推断的说明**：虽然 LimiX 论文和 README 提到 "causal inference"，但这指的是模型通过因果感知的预训练数据获得了更好的泛化能力，**并非**可直接调用的用户级因果推断 API。如需因果推断，建议使用 DoWhy / CausalML / EconML 等专用库。
