"""
LimiX 缺失值插补(Missing Value Imputation) MVP
================================================
数据集: Breast Cancer Wisconsin (sklearn 内置)
参考:   examples/demo_missing_value_imputation.py

核心要点:
  1. 必须设置 mask_prediction=True
  2. 必须使用 MVI 专用配置: reg_default_noretrieval_MVI.json
  3. predict() 的 task_type 使用 "Regression" (MVI 基于回归实现)
  4. 返回值为元组: (y_pred: Tensor, reconstructed_X: np.ndarray)
     - y_pred: 回归预测值(通常不是 MVI 的关注点)
     - reconstructed_X: 重构的全部特征, shape=[n_train + n_test, n_features]
     - 取测试集部分: reconstructed_X[-n_test:]
  5. MVI 前需要对数据做 MinMaxScaler 归一化 + LabelEncoder 处理
     (保证评估时在统一尺度上对比)
  6. MVI 仅 LimiX-16M 支持, LimiX-2M 不支持

用法:
    source .venv/bin/activate
    python test_mvp_mvi.py
"""

import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from huggingface_hub import hf_hub_download

# ── 分布式环境变量 ────────────────────────────────────────────
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29500")

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from inference.predictor import LimiXPredictor


# ── MVI 工具函数 ──────────────────────────────────────────────

def gen_nan(x: np.ndarray, drop_percentage: float, seed: int = 42):
    """在数据中随机注入缺失值 (NaN)

    Args:
        x:               输入数据, 会被原地修改
        drop_percentage:  缺失比例 (0~1)
        seed:             随机种子

    Returns:
        x_with_nan:  被注入 NaN 的数据 (与输入 x 是同一对象)
        x_original:  注入前的完整副本
        nan_mask:    布尔掩码, True 表示该位置被设为 NaN
    """
    if drop_percentage <= 0:
        return x, x.copy(), np.zeros_like(x, dtype=np.bool_)

    rng = np.random.default_rng(seed)
    existing_nan = np.isnan(x)
    valid_pos = np.where(~existing_nan)
    n_valid = len(valid_pos[0])
    assert n_valid > 0, "数据中无有效值"

    n_missing = int(n_valid * drop_percentage)
    chosen = rng.choice(n_valid, size=n_missing, replace=False)

    nan_mask = np.zeros_like(x, dtype=np.bool_)
    nan_mask[valid_pos[0][chosen], valid_pos[1][chosen]] = True

    x_original = x.copy()   # 注入前保存副本
    x[nan_mask] = np.nan     # 原地注入 NaN

    return x, x_original, nan_mask


def detect_categorical_features(x: np.ndarray, max_unique: int = 10):
    """自动检测类别型特征 (唯一值数量 < 阈值的列)

    Returns:
        dict: {column_idx: unique_values_array}
    """
    categories = {}
    data = x.values if isinstance(x, pd.DataFrame) else x
    for idx, col in enumerate(data.T):
        uniq = np.unique(col[~np.isnan(col)])
        if len(uniq) < max_unique:
            categories[idx] = uniq
    return categories


def evaluate_mvi(x_pred: np.ndarray, x_true: np.ndarray,
                 mask: np.ndarray, categories: dict):
    """评估缺失值插补质量

    对被遮蔽的位置, 分别计算:
      - 类别特征: 预测错误率 (将连续预测值映射到最近类别)
      - 数值特征: RMSE

    Returns:
        (cls_error, reg_rmse): 类别错误率, 数值 RMSE
    """
    pred = x_pred.copy()
    true = x_true.copy()

    cat_idx = list(categories.keys())

    # 将连续预测映射到最近的类别值
    for idx in cat_idx:
        dists = np.abs(pred[:, idx][:, np.newaxis] - categories[idx])
        nearest = np.argmin(dists, axis=1)
        pred[:, idx] = categories[idx][nearest]

    cls_errors, reg_errors = [], []
    for idx in range(true.shape[1]):
        col_mask = mask[:, idx]
        if not col_mask.any():
            continue
        if idx in cat_idx:
            cls_errors.append(pred[:, idx][col_mask] != true[:, idx][col_mask])
        else:
            reg_errors.append(pred[:, idx][col_mask] - true[:, idx][col_mask])

    cls_error = np.concatenate(cls_errors).mean() if cls_errors else 0.0
    reg_rmse  = np.sqrt(np.mean(np.concatenate(reg_errors) ** 2)) if reg_errors else 0.0

    return cls_error, reg_rmse


def preprocess_data(X_train_df, X_test_df, y_train_df, y_test_df):
    """数据预处理: 字符串编码 + MinMaxScaler 归一化 + 类型转换

    此预处理遵循官方 demo_missing_value_imputation.py 的流程,
    确保 MVI 评估在归一化尺度上进行.
    """
    scaler = MinMaxScaler()
    le = LabelEncoder()

    # 对字符串列做 LabelEncoder
    for col in X_train_df.columns:
        if X_train_df[col].dtype == "object":
            try:
                col_le = LabelEncoder()
                X_train_df[col] = col_le.fit_transform(X_train_df[col])
                X_test_df[col]  = col_le.transform(X_test_df[col])
            except Exception:
                X_train_df = X_train_df.drop(columns=[col])
                X_test_df  = X_test_df.drop(columns=[col])

    # MinMaxScaler 归一化特征
    X_train_scaled = scaler.fit_transform(X_train_df)
    X_test_scaled  = scaler.transform(X_test_df)

    # LabelEncoder 处理目标变量
    y_train_enc = le.fit_transform(y_train_df.values.ravel())
    y_test_enc  = le.transform(y_test_df.values.ravel())

    return (
        np.asarray(X_train_scaled, dtype=np.float32),
        np.asarray(X_test_scaled, dtype=np.float32),
        np.asarray(y_train_enc, dtype=np.int64),
        np.asarray(y_test_enc, dtype=np.int64),
    )


# ── 主流程 ────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  LimiX 缺失值插补 (MVI) MVP")
    print("=" * 60)

    # ── Step 1: 准备数据 ─────────────────────────────────────
    print("\n[Step 1] 加载并预处理数据集: Breast Cancer Wisconsin")
    X, y = load_breast_cancer(return_X_y=True)
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X, y, test_size=0.33, random_state=42
    )

    X_train, X_test, y_train, y_test = preprocess_data(
        pd.DataFrame(X_train_raw), pd.DataFrame(X_test_raw),
        pd.DataFrame(y_train_raw), pd.DataFrame(y_test_raw),
    )

    print(f"  训练集: {X_train.shape[0]} 样本, {X_train.shape[1]} 特征")
    print(f"  测试集: {X_test.shape[0]} 样本")

    # 检测类别型特征 (用于评估)
    categories = detect_categorical_features(X_train)
    print(f"  检测到类别特征: {len(categories)} 列")

    # ── Step 2: 注入缺失值 ───────────────────────────────────
    drop_rate = 0.3
    print(f"\n[Step 2] 在测试集中注入 {drop_rate*100:.0f}% 缺失值")
    X_test_masked, X_test_original, nan_mask = gen_nan(X_test, drop_rate)
    n_missing = nan_mask.sum()
    n_total   = nan_mask.size
    print(f"  缺失值: {n_missing} / {n_total} ({n_missing/n_total*100:.2f}%)")

    # ── Step 3: 加载模型 ─────────────────────────────────────
    # MVI 仅 LimiX-16M 支持
    model_name = "LimiX-16M"
    print(f"\n[Step 3] 加载模型: {model_name}")
    model_path = hf_hub_download(
        repo_id=f"stableai-org/{model_name}",
        filename=f"{model_name}.ckpt",
        local_dir="./cache",
    )
    print(f"  模型路径: {model_path}")

    # ── Step 4: 初始化预测器 ─────────────────────────────────
    #  MVI 关键参数:
    #    mask_prediction=True     -> 开启缺失值预测
    #    inference_config         -> 必须使用 MVI 专用配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = "config/reg_default_noretrieval_MVI.json"

    print(f"\n[Step 4] 初始化预测器")
    print(f"  设备: {device}")
    print(f"  配置: {config}")
    print(f"  mask_prediction: True")

    model = LimiXPredictor(
        device=device,
        model_path=model_path,
        mask_prediction=True,
        inference_config=config,
    )

    # ── Step 5: 推理预测 ─────────────────────────────────────
    #  MVI predict() 返回元组:
    #    (y_pred: Tensor, reconstructed_X: np.ndarray)
    #  reconstructed_X.shape = [n_train + n_test, n_features]
    #  取测试集部分: reconstructed_X[-n_test:]
    print(f"\n[Step 5] 执行缺失值插补推理...")
    t0 = time.time()

    y_pred, reconstructed_X = model.predict(
        X_train, y_train, X_test_masked, task_type="Regression"
    )

    elapsed = time.time() - t0
    print(f"  推理耗时: {elapsed:.2f}s")

    # 提取测试集的重构特征
    n_test = X_test.shape[0]
    X_reconstructed = reconstructed_X[-n_test:].astype(X_test.dtype)
    print(f"  重构特征形状: {X_reconstructed.shape}")

    # ── Step 6: 评估插补质量 ─────────────────────────────────
    cls_error, reg_rmse = evaluate_mvi(
        X_reconstructed, X_test_original, nan_mask, categories
    )

    print(f"\n[Step 6] 缺失值插补评估结果")
    print(f"  类别特征预测错误率: {cls_error:.4f}")
    print(f"  数值特征预测 RMSE:  {reg_rmse:.4f}")

    print("\n" + "=" * 60)
    print("  缺失值插补 MVP 完成")
    print("=" * 60)

    return X_reconstructed, {"cls_error": cls_error, "reg_rmse": reg_rmse}


if __name__ == "__main__":
    main()
