"""
LimiX 分类任务 MVP
==================
数据集: Breast Cancer Wisconsin (sklearn 内置二分类数据集)
参考:   examples/demo_classification.py, inference_classifier.py

核心要点:
  1. LimiXPredictor 内部自动处理数据预处理(类型转换、类别编码等)
  2. predict() 的 task_type="Classification" 返回 np.ndarray, shape=[n_test, n_classes]
  3. 返回值是概率分布, 各行之和为 1
  4. CPU 不支持 retrieval 模式, 须使用 noretrieval 配置
  5. GPU retrieval 配置区分模型尺寸(16M/2M), noretrieval 配置通用

用法:
    source .venv/bin/activate
    python test_mvp_classification.py
"""

import os
import sys
import time
import numpy as np
import torch

from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, log_loss
from sklearn.model_selection import train_test_split
from huggingface_hub import hf_hub_download

# ── 分布式环境变量(单卡推理也需要, 用于内部初始化) ──────────────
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
    # Apple Silicon MPS 暂不支持(flash_attn 等依赖)
    return torch.device("cpu")


def get_cls_config(device, model_name="LimiX-16M"):
    """根据设备和模型选择分类配置文件

    配置文件体系:
      - cls_default_noretrieval.json     : 无检索, CPU/GPU 通用, 速度快
      - cls_default_16M_retrieval.json   : 16M 模型专用检索配置, 仅 GPU
      - cls_default_2M_retrieval.json    : 2M 模型专用检索配置, 仅 GPU
    """
    if device.type == "cpu":
        return "config/cls_default_noretrieval.json"
    # GPU: 优先使用检索模式(精度更高)
    if "2M" in model_name:
        return "config/cls_default_2M_retrieval.json"
    return "config/cls_default_16M_retrieval.json"


# ── 主流程 ────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  LimiX 分类任务 MVP")
    print("=" * 60)

    # ── Step 1: 准备数据 ─────────────────────────────────────
    print("\n[Step 1] 加载数据集: Breast Cancer Wisconsin")
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.5, random_state=42
    )
    print(f"  训练集: {X_train.shape[0]} 样本, {X_train.shape[1]} 特征")
    print(f"  测试集: {X_test.shape[0]} 样本")
    print(f"  类别数: {len(np.unique(y))}")

    # ── Step 2: 加载模型 ─────────────────────────────────────
    model_name = "LimiX-16M"
    print(f"\n[Step 2] 加载模型: {model_name}")
    model_path = get_model(model_name)
    print(f"  模型路径: {model_path}")

    # ── Step 3: 初始化预测器 ─────────────────────────────────
    device = get_device()
    config = get_cls_config(device, model_name)
    print(f"\n[Step 3] 初始化预测器")
    print(f"  设备: {device}")
    print(f"  配置: {config}")

    clf = LimiXPredictor(
        device=device,
        model_path=model_path,
        inference_config=config,
    )

    # ── Step 4: 推理预测 ─────────────────────────────────────
    #  分类 predict() 返回:
    #    np.ndarray, shape = [n_test, n_classes], 概率分布
    print(f"\n[Step 4] 执行推理...")
    t0 = time.time()

    prediction = clf.predict(X_train, y_train, X_test, task_type="Classification")

    elapsed = time.time() - t0
    print(f"  推理耗时: {elapsed:.2f}s")
    print(f"  输出形状: {prediction.shape}  (样本数 x 类别数)")
    print(f"  输出类型: {type(prediction).__name__}")

    # ── Step 5: 评估指标 ─────────────────────────────────────
    #  prediction[:, 1] = 正类概率 (二分类)
    #  np.argmax(prediction, axis=1) = 预测类别标签
    pred_proba = prediction[:, 1]
    pred_label = np.argmax(prediction, axis=1)

    auc = roc_auc_score(y_test, pred_proba)
    acc = accuracy_score(y_test, pred_label)
    f1  = f1_score(y_test, pred_label)
    ce  = log_loss(y_test, prediction)

    print(f"\n[Step 5] 评估结果")
    print(f"  AUC:       {auc:.4f}")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  Log-Loss:  {ce:.4f}")

    print("\n" + "=" * 60)
    print("  分类任务 MVP 完成")
    print("=" * 60)

    return prediction, {"auc": auc, "accuracy": acc, "f1": f1, "logloss": ce}


if __name__ == "__main__":
    main()
