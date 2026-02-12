# LimiX 使用参考手册

> 基于源码审查、官方文档和 MVP 实测结果整理，供后续使用 LimiX 库时快速查阅。

---

## 一、项目概览

**LimiX（极数）** 是结构化数据通用大模型（LDM），基于专为表格数据优化的 Transformer 架构。

### 适用场景
| 条件 | 说明 |
|------|------|
| 样本量 | < 50,000（推荐） |
| 特征数 | < 10,000 |
| 优势场景 | 小样本表格数据，优于 XGBoost 等传统方法 |
| 不适用 | 样本量极大时硬件需求高，性能可能不及 XGBoost |

### 支持的任务

| 任务 | 状态 | API | MVP 验证 |
|------|------|-----|----------|
| 分类 (Classification) | ✅ | `predict(task_type="Classification")` | ✅ AUC=0.9990 |
| 回归 (Regression) | ✅ | `predict(task_type="Regression")` | ✅ R²=0.83+ |
| 缺失值插补 (MVI) | ✅ | `mask_prediction=True` | ✅ RMSE=0.055 |
| 特征选择 | ✅ | 通过注意力分数实现 | 源码支持 |
| 样本检索 | ✅ | 通过 retrieval 配置实现 | 源码支持 |
| 因果推断 | ❌ | 无用户 API | 仅预训练内部使用 |

### 模型尺寸

| 模型 | 参数量 | 支持任务 | 下载 |
|------|--------|----------|------|
| LimiX-16M | 16M | 分类、回归、MVI | `stableai-org/LimiX-16M` |
| LimiX-2M | 2M | 分类、回归 | `stableai-org/LimiX-2M` |

> **注意**: MVI（缺失值插补）仅 LimiX-16M 支持。

---

## 二、环境配置

### 依赖安装

```bash
# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate

# 核心依赖
pip install torch torchvision torchaudio
pip install scikit-learn pandas huggingface-hub
pip install einops tqdm kditransform hyperopt matplotlib numpy scipy
```

### 模型下载

```python
from huggingface_hub import hf_hub_download

# 16M 模型（推荐，功能完整）
model_path = hf_hub_download(
    repo_id="stableai-org/LimiX-16M",
    filename="LimiX-16M.ckpt",
    local_dir="./cache"
)

# 2M 模型（更快，显存更低，不支持 MVI）
model_path = hf_hub_download(
    repo_id="stableai-org/LimiX-2M",
    filename="LimiX-2M.ckpt",
    local_dir="./cache"
)
```

### 分布式环境变量

即使单卡推理，也需要设置以下环境变量（用于内部初始化）：

```python
import os
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29500")
```

---

## 三、核心 API

### 3.1 LimiXPredictor 构造函数

```python
from inference.predictor import LimiXPredictor

predictor = LimiXPredictor(
    device=torch.device("cuda"),     # 推理设备 (cuda/cpu)
    model_path="cache/LimiX-16M.ckpt",  # 模型文件路径
    inference_config="config/xxx.json",  # 推理配置文件路径或已解析的 list
    mix_precision=True,              # 混合精度 (CPU 自动关闭)
    softmax_temperature=0.9,         # Softmax 温度系数
    mask_prediction=False,           # 是否开启缺失值插补
    outlier_remove_std=12.0,         # 异常值移除标准差阈值
    categorical_features_indices=None,  # 类别特征索引 (暂未使用)
    inference_with_DDP=False,        # 是否使用分布式推理
    seed=0,                          # 随机种子
)
```

**关键约束**:
- `device="cpu"` 时 **不支持 retrieval 配置**，会抛出 ValueError
- `device="cpu"` 时 `mix_precision` 自动关闭
- `mask_prediction=True` 仅配合 MVI 配置和 LimiX-16M 使用

### 3.2 predict() 方法

```python
result = predictor.predict(
    x_train,      # np.ndarray, 训练集特征
    y_train,      # np.ndarray, 训练集标签/目标
    x_test,       # np.ndarray, 测试集特征
    task_type="Classification"  # "Classification" 或 "Regression"
)
```

**返回值差异**（重要！）:

| 模式 | task_type | mask_prediction | 返回类型 | 返回形状 |
|------|-----------|-----------------|----------|----------|
| 分类 | Classification | False | `np.ndarray` | `[n_test, n_classes]` 概率 |
| 分类+MVI | Classification | True | `(np.ndarray, np.ndarray)` | 概率 + 重构特征 |
| 回归 | Regression | False | `torch.Tensor` | `[n_test]` |
| 回归+MVI | Regression | True | `(torch.Tensor, np.ndarray)` | 预测值 + 重构特征 |

> **注意**: 分类返回 `np.ndarray`，回归返回 `torch.Tensor`，需要 `.cpu().numpy()` 转换。

### 3.3 set_inference_config() 动态切换配置

```python
# 运行时切换推理配置（无需重建模型）
predictor.set_inference_config(
    inference_config="config/cls_default_noretrieval.json",
    softmax_temperature=0.8,   # 可选: 更新温度
    seed=42,                   # 可选: 更新种子
)
```

---

## 四、配置文件体系

### 4.1 配置文件总览

| 配置文件 | 任务 | 检索 | 适用设备 | 管线数 |
|---------|------|------|---------|--------|
| `cls_default_noretrieval.json` | 分类 | 无 | CPU/GPU | 4 |
| `cls_default_16M_retrieval.json` | 分类 | 有 | 仅 GPU | 4 |
| `cls_default_2M_retrieval.json` | 分类 | 有 | 仅 GPU | 4 |
| `reg_default_noretrieval.json` | 回归 | 无 | CPU/GPU | 9 |
| `reg_default_16M_retrieval.json` | 回归 | 有 | 仅 GPU | 8 |
| `reg_default_2M_retrieval.json` | 回归 | 有 | 仅 GPU | 8 |
| `reg_default_noretrieval_MVI.json` | MVI | 无 | CPU/GPU | 8 |

### 4.2 配置选择逻辑

```python
def select_config(task, device, model_name="LimiX-16M"):
    is_gpu = device.type != "cpu"
    is_2m  = "2M" in model_name

    if task == "cls":
        if not is_gpu:
            return "config/cls_default_noretrieval.json"
        return "config/cls_default_2M_retrieval.json" if is_2m else "config/cls_default_16M_retrieval.json"

    elif task == "reg":
        if not is_gpu:
            return "config/reg_default_noretrieval.json"
        return "config/reg_default_2M_retrieval.json" if is_2m else "config/reg_default_16M_retrieval.json"

    elif task == "mvi":
        return "config/reg_default_noretrieval_MVI.json"
```

### 4.3 配置文件结构解析

每个配置文件是一个 JSON 数组，每个元素定义一条预处理+推理管线，最终对所有管线做 **ensemble 平均**。

```json
[
  {
    "RebalanceFeatureDistribution": {
      "worker_tags": ["quantile_uniform_10"],  // 特征分布重平衡方法
      "discrete_flag": false,                  // 是否处理离散特征
      "original_flag": true,                   // 是否保留原始特征
      "svd_tag": "svd"                         // SVD 降维 (null=不使用)
    },
    "CategoricalFeatureEncoder": {
      "encoding_strategy": "ordinal_strict_feature_shuffled"  // 类别编码策略
    },
    "FeatureShuffler": {
      "mode": "shuffle"                        // 特征打乱模式
    },
    "retrieval_config": {
      "use_retrieval": false,                  // 是否启用样本检索
      "calculate_feature_attention": false,     // 计算特征注意力
      "calculate_sample_attention": false,      // 计算样本注意力
      "subsample_type": "sample",              // 子采样类型
      "use_type": "mixed",                     // 检索使用方式
      "retrieval_len": 389,                    // 检索长度
      "use_cluster": true,                     // 聚类检索
      "cluster_num": 22                        // 聚类数
    }
  }
]
```

**worker_tags 可选值**:
| 值 | 说明 |
|----|------|
| `"quantile_uniform_10"` | 分位数均匀变换 (n_quantiles=n/10) |
| `"quantile_uniform_5"` | 分位数均匀变换 (n_quantiles=n/5) |
| `"quantile_uniform_all_data"` | 分位数均匀变换 (subsample=全量) |
| `"power"` | PowerTransformer + StandardScaler |
| `null` | 恒等变换 (不做处理) |

**encoding_strategy 可选值**:
| 值 | 说明 |
|----|------|
| `"ordinal_strict_feature_shuffled"` | 严格序数编码+打乱 |
| `"ordinal"` | 普通序数编码 |
| `"onehot"` | 独热编码 |
| `"numeric"` | 不编码 (保持数值) |

---

## 五、三大任务完整代码模板

### 5.1 分类任务

```python
import os, sys, torch, numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from huggingface_hub import hf_hub_download

os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29500")

sys.path.insert(0, os.path.abspath("."))
from inference.predictor import LimiXPredictor

# 1. 数据
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)

# 2. 模型
model_path = hf_hub_download(repo_id="stableai-org/LimiX-16M",
                              filename="LimiX-16M.ckpt", local_dir="./cache")

# 3. 预测器 (CPU 用 noretrieval, GPU 用 retrieval)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = ("config/cls_default_16M_retrieval.json" if device.type == "cuda"
          else "config/cls_default_noretrieval.json")

clf = LimiXPredictor(device=device, model_path=model_path, inference_config=config)

# 4. 推理 -> np.ndarray [n_test, n_classes]
prediction = clf.predict(X_train, y_train, X_test, task_type="Classification")

# 5. 评估
auc = roc_auc_score(y_test, prediction[:, 1])
acc = accuracy_score(y_test, np.argmax(prediction, axis=1))
print(f"AUC: {auc:.4f}, Accuracy: {acc:.4f}")
```

### 5.2 回归任务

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

# 1. 数据
X, y = fetch_california_housing(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

# 2. ★ 关键: y 必须 Z-score 标准化
y_mean, y_std = y_train.mean(), y_train.std()
y_train_norm = (y_train - y_mean) / y_std
y_test_norm  = (y_test  - y_mean) / y_std

# 3. 模型
model_path = hf_hub_download(repo_id="stableai-org/LimiX-16M",
                              filename="LimiX-16M.ckpt", local_dir="./cache")

# 4. 预测器
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = ("config/reg_default_16M_retrieval.json" if device.type == "cuda"
          else "config/reg_default_noretrieval.json")

model = LimiXPredictor(device=device, model_path=model_path, inference_config=config)

# 5. 推理 -> torch.Tensor [n_test] (标准化尺度!)
y_pred = model.predict(X_train, y_train_norm, X_test, task_type="Regression")

# 6. ★ 转换 + 反标准化
y_pred_np = y_pred.cpu().numpy()               # Tensor -> numpy
y_pred_orig = y_pred_np * y_std + y_mean        # 还原原始尺度

# 7. 评估
rmse = root_mean_squared_error(y_test, y_pred_orig)
r2   = r2_score(y_test, y_pred_orig)
print(f"RMSE: {rmse:.4f}, R²: {r2:.4f}")
```

### 5.3 缺失值插补 (MVI)

```python
import os, sys, torch, numpy as np, pandas as pd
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

# 1. 数据 + 预处理 (MVI 需要 MinMaxScaler 归一化)
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

scaler = MinMaxScaler()
le = LabelEncoder()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_test  = scaler.transform(X_test).astype(np.float32)
y_train = le.fit_transform(y_train).astype(np.int64)

# 2. 注入 30% 缺失值
rng = np.random.default_rng(42)
mask = rng.random(X_test.shape) < 0.3
X_test_original = X_test.copy()
X_test[mask] = np.nan

# 3. 模型 (MVI 仅支持 LimiX-16M)
model_path = hf_hub_download(repo_id="stableai-org/LimiX-16M",
                              filename="LimiX-16M.ckpt", local_dir="./cache")

# 4. ★ 关键: mask_prediction=True + MVI 专用配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LimiXPredictor(
    device=device, model_path=model_path,
    mask_prediction=True,
    inference_config="config/reg_default_noretrieval_MVI.json",
)

# 5. 推理 -> (Tensor, np.ndarray)
y_pred, reconstructed_X = model.predict(X_train, y_train, X_test, task_type="Regression")

# 6. 提取重构的测试集特征
X_imputed = reconstructed_X[-X_test.shape[0]:].astype(np.float32)

# 7. 评估 (仅在被遮蔽的位置比较)
errors = X_imputed[mask] - X_test_original[mask]
rmse = np.sqrt(np.mean(errors ** 2))
print(f"MVI RMSE: {rmse:.4f}")
```

---

## 六、高级功能

### 6.1 样本检索 (Retrieval Ensemble)

检索模式通过注意力机制选择最相关的训练样本，提升预测精度。**仅 GPU 支持**。

```python
# 使用 retrieval 配置即可自动启用
clf = LimiXPredictor(
    device=torch.device("cuda"),
    model_path=model_path,
    inference_config="config/cls_default_16M_retrieval.json",  # 含 retrieval
)
```

**retrieval_config 关键参数**:
- `use_retrieval`: 是否启用
- `calculate_sample_attention`: 计算样本注意力分数
- `calculate_feature_attention`: 计算特征注意力分数
- `subsample_type`: "sample"(样本级) 或 "feature"(特征级)
- `use_type`: "only_sample" 或 "mixed"
- `retrieval_len`: 检索长度 (整数或 "dynamic")
- `use_cluster`: 是否使用聚类
- `cluster_num`: 聚类数

### 6.2 Optuna 超参搜索 (GPU)

```python
from retrieval_extension.retrieval_search_space.inference_search import RetrievalSearchHyperparameters

searcher = RetrievalSearchHyperparameters(
    args=dict(device_id=0, model_path=model_path),
    trainX=X_train, trainy=y_train,
    testX=X_test, testy=y_test,
)

best_config, best_score = searcher.search(
    n_trials=10,
    metric="AUC",                                    # "AUC", "accuracy", "f1"
    inference_config="config/cls_default_retrieval.json",
    task_type="cls",                                  # "cls" 或 "reg"
)
```

### 6.3 分布式推理 (多 GPU)

```bash
# 8 卡分布式分类推理
torchrun --nproc_per_node=8 inference_classifier.py \
    --save_name my_result \
    --inference_config_path config/cls_default_16M_retrieval.json \
    --data_dir ./data \
    --inference_with_DDP
```

### 6.4 批量数据集评估

项目提供了完整的批量评估脚本，可遍历目录下所有数据集：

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

## 七、关于因果推断的澄清

虽然 LimiX 论文和 README 提到 "causal inference"，但经过完整代码审查：

| 方面 | 状态 |
|------|------|
| 预训练使用因果模型 (SCM/DAG) 生成数据 | ✅ 是（内部训练用） |
| 用户可用的因果推断 API | ❌ 否 |
| ATE / CATE / ITE 估计 | ❌ 不支持 |
| 因果图构建 / Do-calculus | ❌ 不支持 |
| 代码中 `causal=False` 参数 | Flash Attention 的因果掩码，非因果推断 |

**结论**: LimiX 的 "因果推断能力" 指模型通过因果感知的预训练数据获得了更好的泛化能力，**不是**用户可直接调用的推理功能。如需因果推断，建议使用 DoWhy / CausalML / EconML 等专用库。

---

## 八、项目目录结构

```
LimiX/
├── config/                          # 推理配置文件
│   ├── cls_default_noretrieval.json
│   ├── cls_default_16M_retrieval.json
│   ├── cls_default_2M_retrieval.json
│   ├── reg_default_noretrieval.json
│   ├── reg_default_16M_retrieval.json
│   ├── reg_default_2M_retrieval.json
│   └── reg_default_noretrieval_MVI.json
├── inference/                       # 推理核心模块
│   ├── predictor.py                # LimiXPredictor 类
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
├── examples/                       # 官方示例
│   ├── demo_classification.py
│   ├── demo_regression.py
│   └── demo_missing_value_imputation.py
├── inference_classifier.py         # 分类批量评估脚本
├── inference_regression.py         # 回归批量评估脚本
├── test_mvp_classification.py      # 分类 MVP
├── test_mvp_regression.py          # 回归 MVP
└── test_mvp_mvi.py                # 缺失值插补 MVP
```

---

## 九、MVP 测试结果

| 任务 | 数据集 | 配置 | 设备 | 结果 | 脚本 |
|------|--------|------|------|------|------|
| 分类 | Breast Cancer (284/285) | cls_noretrieval (4管线) | CPU | AUC=0.9990, Acc=0.9825 | `test_mvp_classification.py` |
| 回归 | California Housing (3000子集) | reg_noretrieval (9管线) | CPU | R²=0.8387, RMSE=0.4688 | `test_mvp_regression.py` |
| MVI | Breast Cancer (381/188, 30%缺失) | MVI (8管线) | CPU | 分类错误=0, 数值RMSE=0.055 | `test_mvp_mvi.py` |

---

## 十、常见注意事项

### 必须做的
1. **设置分布式环境变量** — 即使单卡也需要 `RANK`, `WORLD_SIZE` 等
2. **回归 y 标准化** — `y_train_norm = (y_train - y_mean) / y_std`，传标准化后的值
3. **回归结果转 numpy** — `y_pred.cpu().numpy()`，分类结果已是 numpy 无需转换
4. **MVI 设 `mask_prediction=True`** — 否则不返回重构特征

### 不能做的
1. **CPU 不能用 retrieval 配置** — 会直接报错
2. **LimiX-2M 不能做 MVI** — 仅 16M 支持
3. **不要在 CPU 上跑大数据集全量回归** — 9 管线 × 20k 样本 ≈ 数分钟
4. **回归不要传原始 y** — 必须标准化，否则精度大幅下降

### 性能建议
- **GPU**: 使用 retrieval 配置获得最佳精度
- **CPU**: 使用 noretrieval 配置，大数据集做子采样
- **显存不足**: 用 LimiX-2M 替代 16M，或用 noretrieval 配置
- **速度优先**: noretrieval 配置，速度快 5-10 倍
