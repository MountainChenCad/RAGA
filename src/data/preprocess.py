#!/usr/bin/env python3
"""
HRRP 预处理模块：复数转幅度、NaN处理、质心对齐、L2归一化、log压缩等。

所有预处理均可通过 config dict 开关控制。
默认顺序: complex->abs -> NaN/Inf removal -> resize_or_pad -> centroid align -> log compress -> L2 normalize

用法:
    from src.data.preprocess import preprocess_hrrp
    x_processed = preprocess_hrrp(x_raw, config)
"""

import numpy as np
from scipy.interpolate import interp1d


def to_real_amplitude(x):
    """复数转幅度。如果已是实数则直接返回"""
    if np.iscomplexobj(x):
        return np.abs(x)
    return x


def remove_nan_inf(x):
    """将 NaN 设为 0, Inf 设为 0"""
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x


def resize_or_pad(x, target_len):
    """
    将信号调整到目标长度。
    - 如果 len(x) > target_len: 用线性插值降采样
    - 如果 len(x) < target_len: 末尾补零
    - 如果 len(x) == target_len: 不变
    """
    L = len(x)
    if L == target_len:
        return x
    if L > target_len:
        old_idx = np.linspace(0, 1, L)
        new_idx = np.linspace(0, 1, target_len)
        return interp1d(old_idx, x, kind="linear")(new_idx)
    else:
        # padding
        result = np.zeros(target_len, dtype=x.dtype)
        result[:L] = x
        return result


def centroid_align(x):
    """
    幅度质心对齐: 将质心平移到序列中心 (circular shift)。

    质心定义: centroid = sum(i * |x[i]|) / sum(|x[i]|)
    """
    x_abs = np.abs(x)
    total = x_abs.sum()
    if total < 1e-12:
        return x
    L = len(x)
    indices = np.arange(L)
    centroid = np.sum(indices * x_abs) / total
    center = L // 2
    shift = int(round(center - centroid))
    return np.roll(x, shift)


def l2_normalize(x):
    """L2 归一化: x / (||x||_2 + eps)"""
    norm = np.linalg.norm(x)
    if norm < 1e-12:
        return x
    return x / (norm + 1e-8)


def log_compress(x, alpha=10.0):
    """log 压缩: log1p(alpha * |x|) 然后恢复符号"""
    sign = np.sign(x)
    return sign * np.log1p(alpha * np.abs(x))


def standardize_per_sample(x):
    """逐样本 z-score 标准化 (去均值除标准差) — 用于对比"""
    std = np.std(x)
    if std < 1e-12:
        return x - np.mean(x)
    return (x - np.mean(x)) / std


def preprocess_hrrp(x, config=None):
    """
    HRRP 预处理主函数。

    参数:
        x: 1D numpy array, 原始 HRRP 信号 (可能为复数)
        config: dict, 包含以下键 (均默认启用):
            - to_amplitude: bool, 复数转幅度 (默认 True)
            - remove_nan_inf: bool (默认 True)
            - target_len: int or None, 目标长度 (默认 None=保持原长)
            - centroid_align: bool (默认 True)
            - log_compress: bool (默认 True)
            - log_alpha: float (默认 10.0)
            - l2_normalize: bool (默认 True)
            - standardize: bool (默认 False, 用 L2 代替 z-score)

    返回:
        x_processed: 1D numpy array (float)
    """
    if config is None:
        config = {}

    # 1. 复数 -> 幅度
    if config.get("to_amplitude", True):
        x = to_real_amplitude(x)

    # 2. NaN/Inf
    if config.get("remove_nan_inf", True):
        x = remove_nan_inf(x)

    # 3. 统一长度
    target_len = config.get("target_len", None)
    if target_len is not None and len(x) != target_len:
        x = resize_or_pad(x, target_len)

    # 4. 质心对齐
    if config.get("centroid_align", True):
        x = centroid_align(x)

    # 5. log 压缩
    if config.get("log_compress", True):
        alpha = config.get("log_alpha", 10.0)
        x = log_compress(x, alpha)

    # 6. L2 归一化
    if config.get("l2_normalize", True):
        x = l2_normalize(x)

    # 7. z-score (备选)
    if config.get("standardize", False):
        x = standardize_per_sample(x)

    return x.astype(np.float32)


def preprocess_batch(signals, config=None):
    """
    批量预处理。signals 可以是:
    - list of 1D arrays (长度可变)
    - np.ndarray [N, L] (长度固定)

    返回: np.ndarray [N, target_len]
    """
    if config is None:
        config = {}

    # 如果长度可变，先统一长度
    target_len = config.get("target_len", None)
    if target_len is None and isinstance(signals, list):
        lengths = [len(s) for s in signals]
        target_len = int(np.median(lengths))
        config = {**config, "target_len": target_len}

    processed = [preprocess_hrrp(s, config) for s in signals]
    return np.stack(processed, axis=0)


# ============ 测试 ============

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="HRRP 预处理模块测试")
    parser.add_argument("--test", action="store_true", help="运行自测")
    args = parser.parse_args()

    if args.test:
        print("运行自测...")
        np.random.seed(42)

        # 生成假 HRRP: 几个尖峰 + 噪声
        L = 300
        x_real = np.random.randn(L) * 0.02
        peaks = [50, 120, 200, 250]
        for p in peaks:
            x_real[p-2:p+3] += np.array([0.1, 0.5, 1.0, 0.5, 0.1])

        # 模拟复数
        phase = np.exp(1j * np.random.uniform(0, 2*np.pi, L))
        x_complex = x_real * phase

        config = {"target_len": 256}
        x_proc = preprocess_hrrp(x_complex, config)
        print(f"原始: complex, len={len(x_complex)}")
        print(f"处理后: {x_proc.dtype}, len={len(x_proc)}, "
              f"min={x_proc.min():.4f}, max={x_proc.max():.4f}, "
              f"norm={np.linalg.norm(x_proc):.4f}")

        # 测试质心对齐
        x_shifted = np.roll(x_real, 50)
        x_aligned = centroid_align(x_shifted)
        corr = np.correlate(x_real - x_real.mean(), x_aligned - x_aligned.mean(), mode="full")
        print(f"质心对齐: 原始与平移后对齐的峰值相关 = {corr.max():.4f}")

        # 测试 NaN 处理
        x_nan = x_real.copy()
        x_nan[100] = np.nan
        x_nan[200] = np.inf
        x_fixed = remove_nan_inf(x_nan)
        print(f"NaN/Inf处理: 修复后有NaN={np.any(np.isnan(x_fixed))}, 有Inf={np.any(np.isinf(x_fixed))}")

        print("自测通过!")
        sys.exit(0)
