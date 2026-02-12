"""
LimiX 回归任务 MVP
==================
数据集: California Housing (sklearn 内置回归数据集)
参考:   examples/demo_regression.py, inference_regression.py

核心要点:
  1. y_train 必须进行 Z-score 标准化后再传入 predict()
  2. predict() 的 task_type="Regression" 返回 torch.Tensor, shape=[n_test]
  3. 需要手动 .cpu().numpy() 转换为 numpy 数组
  4. 预测结果在标准化尺度上, 需反标准化还原原始值
  5. CPU 模式: 大数据集(>5000)推理较慢, 可用子集测试
  6. reg_default_noretrieval.json 包含 9 条管线(ensemble), 精度高但耗时

用法:
    source .venv/bin/activate
    python test_mvp_regression.py
"""

import os
import sys
import time
from functools import partial

import numpy as np
import torch

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from huggingface_hub import hf_hub_download

try:
    from sklearn.metrics import root_mean_squared_error as rmse_score
except ImportError:
    from sklearn.metrics import mean_squared_error
    rmse_score = partial(mean_squared_error, squared=False)

# ── 分布式环境变量 ────────────────────────────────────────────
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29500")

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from inference.predictor import LimiXPredictor


# ── 工具函数 ──────────────────────────────────────────────────

def get_model(model_name="LimiX-16M"):
    """从 HuggingFace 下载模型(已缓存则跳过)"""
    repo_id = f"stableai-org/{model_name}"
    filename = f"{model_name}.ckpt"
    return hf_hub_download(repo_id=repo_id, filename=filename, local_dir="./cache")


def get_device():
    """自动检测可用设备"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_reg_config(device, model_name="LimiX-16M"):
    """根据设备和模型选择回归配置文件

    配置文件体系:
      - reg_default_noretrieval.json     : 无检索, CPU/GPU 通用, 9 管线 ensemble
      - reg_default_16M_retrieval.json   : 16M 检索配置, 仅 GPU, 8 管线
      - reg_default_2M_retrieval.json    : 2M 检索配置, 仅 GPU, 8 管线
    """
    if device.type == "cpu":
        return "config/reg_default_noretrieval.json"
    if "2M" in model_name:
        return "config/reg_default_2M_retrieval.json"
    return "config/reg_default_16M_retrieval.json"


# ── 主流程 ────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  LimiX 回归任务 MVP")
    print("=" * 60)

    # ── Step 1: 准备数据 ─────────────────────────────────────
    print("\n[Step 1] 加载数据集: California Housing")
    house_data = fetch_california_housing()
    X, y = house_data.data, house_data.target

    device = get_device()

    # CPU 模式下对大数据集做子采样以控制推理时间
    # (reg_default_noretrieval.json 有 9 条管线, 全量数据 CPU 推理约需数分钟)
    if device.type == "cpu" and len(X) > 3000:
        print(f"  [CPU 模式] 原始数据 {len(X)} 样本, 子采样至 3000 以加速测试")
        indices = np.random.default_rng(42).choice(len(X), size=3000, replace=False)
        X, y = X[indices], y[indices]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.33, random_state=42
    )
    print(f"  训练集: {X_train.shape[0]} 样本, {X_train.shape[1]} 特征")
    print(f"  测试集: {X_test.shape[0]} 样本")

    # ── Step 2: 标准化目标变量 ───────────────────────────────
    #  回归任务要求: y_train 必须 Z-score 标准化后传入模型
    #  模型输出也在标准化尺度上, 需要反标准化还原
    y_mean = y_train.mean()
    y_std  = y_train.std()
    y_train_norm = (y_train - y_mean) / y_std
    y_test_norm  = (y_test  - y_mean) / y_std

    print(f"\n[Step 2] 目标变量标准化")
    print(f"  y_mean = {y_mean:.4f}, y_std = {y_std:.4f}")

    # ── Step 3: 加载模型 ─────────────────────────────────────
    model_name = "LimiX-16M"
    print(f"\n[Step 3] 加载模型: {model_name}")
    model_path = get_model(model_name)
    print(f"  模型路径: {model_path}")

    # ── Step 4: 初始化预测器 ─────────────────────────────────
    config = get_reg_config(device, model_name)
    print(f"\n[Step 4] 初始化预测器")
    print(f"  设备: {device}")
    print(f"  配置: {config}")

    model = LimiXPredictor(
        device=device,
        model_path=model_path,
        inference_config=config,
    )

    # ── Step 5: 推理预测 ─────────────────────────────────────
    #  回归 predict() 返回:
    #    torch.Tensor, shape = [n_test]  (标准化尺度)
    #  注意: 传入的是标准化后的 y_train_norm, 非原始 y_train
    print(f"\n[Step 5] 执行推理...")
    t0 = time.time()

    y_pred = model.predict(X_train, y_train_norm, X_test, task_type="Regression")

    elapsed = time.time() - t0
    print(f"  推理耗时: {elapsed:.2f}s")

    # 转换为 numpy (回归返回 torch.Tensor, 需手动转换)
    y_pred_np = y_pred.cpu().numpy() if hasattr(y_pred, "cpu") else np.asarray(y_pred)
    print(f"  输出形状: {y_pred_np.shape}")
    print(f"  输出类型: torch.Tensor -> numpy (已转换)")

    # ── Step 6: 评估指标 ─────────────────────────────────────
    # 标准化尺度
    rmse_norm = rmse_score(y_test_norm, y_pred_np)
    r2_norm   = r2_score(y_test_norm, y_pred_np)

    # 原始尺度 (反标准化)
    y_pred_original = y_pred_np * y_std + y_mean
    rmse_orig = rmse_score(y_test, y_pred_original)
    r2_orig   = r2_score(y_test, y_pred_original)

    print(f"\n[Step 6] 评估结果")
    print(f"  === 标准化尺度 ===")
    print(f"  RMSE: {rmse_norm:.4f}")
    print(f"  R^2:  {r2_norm:.4f}")
    print(f"  === 原始尺度 ===")
    print(f"  RMSE: {rmse_orig:.4f}  (单位: 万美元)")
    print(f"  R^2:  {r2_orig:.4f}")

    print("\n" + "=" * 60)
    print("  回归任务 MVP 完成")
    print("=" * 60)

    return y_pred_original, {
        "rmse_norm": rmse_norm, "r2_norm": r2_norm,
        "rmse_orig": rmse_orig, "r2_orig": r2_orig,
    }


if __name__ == "__main__":
    main()
