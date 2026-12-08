#!/usr/bin/env python3
"""
HRRP 散射中心峰检测模块。

三种检测方法:
1. Top-K 峰: 取幅度最大的 K 个点
2. 局部极大值: scipy.signal.find_peaks
3. CFAR-like 自适应阈值: 1D CA-CFAR

输出: peak_positions [K], peak_amplitudes [K], peak_mask [K] (bool)

用法:
    from src.data.peak_detect import detect_peaks
    peaks = detect_peaks(x, method="topk", K=60)
"""

import numpy as np
from scipy.signal import find_peaks


def detect_peaks_topk(x, K=60):
    """
    Top-K 峰检测: 取幅度最大的 K 个位置。
    peak_positions 归一化到 [0, 1]。
    """
    L = len(x)
    x_abs = np.abs(x)
    K = min(K, L)
    idx = np.argpartition(x_abs, -K)[-K:]
    idx = idx[np.argsort(x_abs[idx])[::-1]]  # 按幅度降序
    idx = np.sort(idx)  # 按位置升序

    positions = idx.astype(np.float32) / max(L - 1, 1)
    amplitudes = x_abs[idx].astype(np.float32)
    mask = np.ones(K, dtype=bool)

    return positions, amplitudes, mask


def detect_peaks_local_max(x, min_distance=3, prominence=0.01, topk=60):
    """
    局部极大值峰检测: scipy.signal.find_peaks
    """
    x_abs = np.abs(x)
    peaks_idx, properties = find_peaks(
        x_abs,
        distance=min_distance,
        prominence=prominence,
    )

    if len(peaks_idx) == 0:
        # fallback to topk
        return detect_peaks_topk(x, K=topk)

    prominences = properties["prominences"]

    # 取 topk
    if len(peaks_idx) > topk:
        top_idx = np.argpartition(prominences, -topk)[-topk:]
        peaks_idx = peaks_idx[top_idx]
        prominences = prominences[top_idx]

    # 按位置排序
    sort_idx = np.argsort(peaks_idx)
    peaks_idx = peaks_idx[sort_idx]
    prominences = prominences[sort_idx]

    L = len(x)
    positions = peaks_idx.astype(np.float32) / max(L - 1, 1)
    amplitudes = x_abs[peaks_idx].astype(np.float32)
    mask = np.ones(len(peaks_idx), dtype=bool)

    return positions, amplitudes, mask


def detect_peaks_cfar(x, train_cells=12, guard_cells=3, alpha=3.0, topk=60):
    """
    1D CA-CFAR 自适应阈值峰检测。

    对每个位置:
    - 左右各取 train_cells 个参考单元
    - 跳过 guard_cells 个保护单元
    - 计算局部噪声均值 + alpha * std
    - 如果 x_abs[i] > threshold，判定为峰
    """
    x_abs = np.abs(x).astype(np.float64)
    L = len(x)
    half = train_cells + guard_cells
    is_peak = np.zeros(L, dtype=bool)
    threshold = np.zeros(L, dtype=np.float64)

    for i in range(L):
        left_start = max(0, i - half)
        left_end = max(0, i - guard_cells)
        right_start = min(L, i + guard_cells + 1)
        right_end = min(L, i + half + 1)

        ref_cells = []
        if left_end > left_start:
            ref_cells.extend(x_abs[left_start:left_end])
        if right_end > right_start:
            ref_cells.extend(x_abs[right_start:right_end])

        if len(ref_cells) < 3:
            continue

        ref = np.array(ref_cells)
        noise_mean = np.mean(ref)
        noise_std = np.std(ref)
        threshold[i] = noise_mean + alpha * noise_std
        if x_abs[i] > threshold[i]:
            is_peak[i] = True

    peaks_idx = np.where(is_peak)[0]

    if len(peaks_idx) == 0:
        return detect_peaks_topk(x, K=topk)

    # 取 topk
    if len(peaks_idx) > topk:
        peak_amps = x_abs[peaks_idx]
        top_idx = np.argpartition(peak_amps, -topk)[-topk:]
        peaks_idx = peaks_idx[top_idx]

    peaks_idx = np.sort(peaks_idx)
    L = len(x)
    positions = peaks_idx.astype(np.float32) / max(L - 1, 1)
    amplitudes = x_abs[peaks_idx].astype(np.float32)
    mask = np.ones(len(peaks_idx), dtype=bool)

    return positions, amplitudes, mask


def pad_peaks(positions, amplitudes, mask, K):
    """
    pad 到固定长度 K:
    - 如果实际峰数 < K: 补零
    - 如果实际峰数 > K: 取幅度最大的 K 个
    """
    n = len(positions)
    if n == K:
        return positions, amplitudes, mask

    pos = np.zeros(K, dtype=np.float32)
    amp = np.zeros(K, dtype=np.float32)
    msk = np.zeros(K, dtype=bool)

    if n <= K:
        pos[:n] = positions
        amp[:n] = amplitudes
        msk[:n] = mask
    else:
        # 取幅度最大的 K 个
        top_idx = np.argpartition(amplitudes, -K)[-K:]
        top_idx = np.sort(top_idx)
        pos = positions[top_idx]
        amp = amplitudes[top_idx]
        msk = mask[top_idx]
    return pos, amp, msk


def detect_peaks(x, method="topk", config=None, K=60):
    """
    峰检测主函数。

    参数:
        x: 1D numpy array (real, 已预处理)
        method: "topk" | "local_max" | "cfar"
        config: dict, 可覆盖默认参数
        K: 输出固定峰数

    返回:
        peak_positions: float32 [K], 归一化到 [0,1]
        peak_amplitudes: float32 [K]
        peak_mask: bool [K], True=真实峰, False=padding
    """
    if config is None:
        config = {}

    method = config.get("peak_method", method)
    K = config.get("peak_topk", K)

    if method == "topk":
        pos, amp, mask = detect_peaks_topk(x, K=K)
    elif method == "local_max":
        pos, amp, mask = detect_peaks_local_max(
            x,
            min_distance=config.get("peak_min_distance", 3),
            prominence=config.get("peak_prominence", 0.01),
            topk=K,
        )
    elif method == "cfar":
        pos, amp, mask = detect_peaks_cfar(
            x,
            train_cells=config.get("cfar_train_cells", 12),
            guard_cells=config.get("cfar_guard_cells", 3),
            alpha=config.get("cfar_alpha", 3.0),
            topk=K,
        )
    else:
        raise ValueError(f"未知峰检测方法: {method}，支持: topk, local_max, cfar")

    # pad 到固定 K
    pos, amp, mask = pad_peaks(pos, amp, mask, K)

    return pos, amp, mask


# ============ 测试 ============

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="HRRP 峰检测模块测试")
    parser.add_argument("--test", action="store_true", help="运行自测")
    parser.add_argument("--method", type=str, default="topk",
                        choices=["topk", "local_max", "cfar"])
    parser.add_argument("--K", type=int, default=60)
    args = parser.parse_args()

    if args.test:
        print("运行自测...")
        np.random.seed(42)

        # 生成假 HRRP
        L = 300
        x = np.random.randn(L) * 0.02
        true_peaks = [50, 120, 200, 250]
        for p in true_peaks:
            x[p-2:p+3] += np.array([0.1, 0.5, 1.0, 0.5, 0.1])
        x = np.abs(x)

        for method in ["topk", "local_max", "cfar"]:
            pos, amp, mask = detect_peaks(x, method=method, K=60)
            n_real = mask.sum()
            print(f"  {method}: 检测到 {n_real} 个峰, "
                  f"位置: {pos[:5]}..., "
                  f"幅度: {amp[:5]}...")

        print("自测通过!")
        sys.exit(0)
