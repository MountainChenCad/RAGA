#!/usr/bin/env python3
"""
build_measured_hrrp_tokens.py
=============================
将实测单通道 HRRP 数据（hrrp_dataset/**/*.npz）转换为 7D peak token，
兼容 sim-pretrained GINE encoder 的输入 schema。

策略: mono-replicated 4-pol surrogate —— 用单通道幅度填充所有 4 个极化维。

预处理链（简化自 sim 管线）:
  abs → centroid_align → resize_or_pad(512) → log1p(10x) → L2 normalize
然后:
  detect_peaks(method="topk", K=60) → 构建 [N, 60, 7] token

用法:
  # Dry run: 每类 2 帧, 每帧 5 脉冲, 生成可视化 PDF
  PYTHONPATH=. python scripts/measured/build_measured_hrrp_tokens.py --dry_run

  # 全量处理
  PYTHONPATH=. python scripts/measured/build_measured_hrrp_tokens.py
"""

import argparse
import glob
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# ── project root ──
PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJ_ROOT)

from src.data.peak_detect import detect_peaks


# ═══════════════════════════════════════════════════════════════════════
# Pre-defined frame-level splits (based on original ISAR imaging schedule)
# ═══════════════════════════════════════════════════════════════════════

SPLITS = {
    "cesna": {
        "train": ["im1", "im257", "im1025", "im2049", "im3073", "im4097",
                   "im5121", "im6145", "im7169", "im8193", "im9217"],
        "val":   ["im10241", "im11265", "im12289", "im13313"],
        "test":  ["im14337", "im15361", "im16385", "im17409"],
    },
    "d715": {
        "train": ["d715_8000_9022", "d715_8500_9522", "d715_9000_10022"],
        "val":   ["d715_9500_10522", "d715_10000_11022"],
        "test":  ["d715_10500_11522", "d715_11000_12022", "d715_11500_12522",
                   "d715_12000_13022", "d715_12500_13522"],
    },
    "yak": {
        "train": ["yak_8000_9022", "yak_8500_9522", "yak_9000_10022",
                   "yak_9500_10522"],
        "val":   ["yak_10000_11022", "yak_10500_11522"],
        "test":  ["yak_11000_12022", "yak_12000_13022", "yak_12500_13522"],
    },
}

# ═══════════════════════════════════════════════════════════════════════
# Label mapping
# ═══════════════════════════════════════════════════════════════════════

def class_name_to_label(name: str) -> int:
    """将 class_name 映射到整数标签: cesna→0, d715→1, yak→2"""
    name_lower = name.lower().strip()
    if "cesna" in name_lower:
        return 0
    elif "d715" in name_lower:
        return 1
    elif "yak" in name_lower:
        return 2
    else:
        raise ValueError(f"Unknown class_name: {name}")


# ═══════════════════════════════════════════════════════════════════════
# Preprocessing functions (replicating sim pipeline)
# ═══════════════════════════════════════════════════════════════════════

def centroid_align(x: np.ndarray) -> np.ndarray:
    """
    幅度质心对齐: 将质心平移到序列中心 (circular shift)。
    Identical to src/data/preprocess.py:centroid_align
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


def resize_or_pad(x: np.ndarray, target_len: int) -> np.ndarray:
    """
    统一长度:
    - L > target_len: 线性插值降采样
    - L < target_len: 末尾补零
    - L == target_len: 不变
    Identical to src/data/preprocess.py:resize_or_pad
    """
    L = len(x)
    if L == target_len:
        return x
    if L > target_len:
        from scipy.interpolate import interp1d
        old_idx = np.linspace(0, 1, L)
        new_idx = np.linspace(0, 1, target_len)
        return interp1d(old_idx, x, kind="linear")(new_idx)
    else:
        result = np.zeros(target_len, dtype=x.dtype)
        result[:L] = x
        return result


def log_compress(x: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    """log 压缩: sign(x) * log1p(alpha * abs(x))"""
    sign = np.sign(x)
    return sign * np.log1p(alpha * np.abs(x))


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """L2 归一化: x / (||x||_2 + 1e-8)"""
    norm = np.linalg.norm(x)
    if norm < 1e-12:
        return x
    return x / (norm + 1e-8)


def preprocess_mono_hrrp(signal_1d: np.ndarray, target_len: int = 512) -> np.ndarray:
    """
    实测单通道 HRRP 预处理链:
      abs → centroid_align → resize_or_pad(target_len) → log1p(10x) → L2 normalize

    Args:
        signal_1d: 1D numpy array, 原始 HRRP 幅度或复数 (取 abs)
        target_len: 目标长度

    Returns:
        float32 array, shape [target_len]
    """
    # 1. abs (if complex, otherwise passthrough)
    if np.iscomplexobj(signal_1d):
        x = np.abs(signal_1d).astype(np.float64)
    else:
        x = signal_1d.astype(np.float64)

    # NaN/Inf removal
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    # 2. centroid align (on original length)
    x = centroid_align(x)

    # 3. resize or pad to target_len
    x = resize_or_pad(x, target_len)

    # 4. log compress
    x = log_compress(x, alpha=10.0)

    # 5. L2 normalize
    x = l2_normalize(x)

    return x.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════
# Token building
# ═══════════════════════════════════════════════════════════════════════

def build_mono_surrogate_tokens(preprocessed_signal: np.ndarray,
                                top_k: int = 60) -> np.ndarray:
    """
    从预处理后的单通道 HRRP 构建 7D mono-replicated surrogate tokens。

    7D schema (matching sim peak cache):
      dim0: range_bin_norm (peak position / (L-1), in [0,1])
      dim1: CoHH amplitude at peak  → mono_amp
      dim2: CoHV amplitude at peak  → mono_amp
      dim3: CoVH amplitude at peak  → mono_amp
      dim4: CoVV amplitude at peak  → mono_amp
      dim5: amp_mean (mean of 4 pols) → mono_amp
      dim6: amp_max (max of 4 pols)  → mono_amp

    Returns:
        tokens: float32 array, shape [top_k, 7]
        mask:   bool array, shape [top_k]
    """
    L = len(preprocessed_signal)

    # detect peaks on preprocessed signal
    positions, amplitudes, mask = detect_peaks(preprocessed_signal,
                                                method="topk", K=top_k)
    # positions is already [0,1] normalized from detect_peaks

    # mono replicated: all 6 amplitude dimensions get the same value
    mono_amp = amplitudes.astype(np.float32)  # [K]

    tokens = np.stack([
        positions.astype(np.float32),   # dim0: range_bin_norm
        mono_amp,                        # dim1: CoHH amp
        mono_amp,                        # dim2: CoHV amp
        mono_amp,                        # dim3: CoVH amp
        mono_amp,                        # dim4: CoVV amp
        mono_amp,                        # dim5: amp_mean
        mono_amp,                        # dim6: amp_max
    ], axis=-1).astype(np.float32)      # [K, 7]

    return tokens, mask.astype(bool)


# ═══════════════════════════════════════════════════════════════════════
# Split inference
# ═══════════════════════════════════════════════════════════════════════

def infer_split(class_name: str, frame_stem: str) -> str:
    """
    根据 class_name 和 frame_stem 推断 split。
    - SNR 子集 (d715_snr, yak_snr): 全部 snr_test
    - 姿态集: 查 SPLITS 字典
    - 如果查不到, fallback 到 "unused"
    """
    class_lower = class_name.lower().strip()

    # SNR subsets → snr_test
    if "snr" in class_lower:
        return "snr_test"

    # 解析 base class for SPLITS lookup
    if "cesna" in class_lower:
        base = "cesna"
    elif "d715" in class_lower:
        base = "d715"
    elif "yak" in class_lower:
        base = "yak"
    else:
        return "unused"

    splits_dict = SPLITS.get(base)
    if splits_dict is None:
        return "unused"

    for split_name, frame_list in splits_dict.items():
        if frame_stem in frame_list:
            return split_name

    return "unused"


def extract_snr_db(frame_stem: str) -> float:
    """从 SNR 文件名提取 SNR 值 (dB); 非 SNR 文件返回 NaN"""
    # Expected format: d715_snr_X or yak_snr_X where X is e.g. -5, 5, 9
    parts = frame_stem.split("_snr_")
    if len(parts) == 2:
        try:
            return float(parts[1])
        except ValueError:
            pass
    return float("nan")


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="将实测单通道 HRRP 转为 7D peak token (mono-replicated 4-pol surrogate)"
    )
    parser.add_argument("--data_root", type=str, default="data/measured/hrrp",
                        help="实测 HRRP 根目录 (默认: data/measured/hrrp)")
    parser.add_argument("--out_dir", type=str,
                        default="data/processed/measured/hrrp_tokens",
                        help="输出目录 (默认: data/processed/measured/hrrp_tokens)")
    parser.add_argument("--target_len", type=int, default=512,
                        help="HRRP 统一长度 (默认: 512)")
    parser.add_argument("--top_k", type=int, default=60,
                        help="每 HRRP 保留 peak 数 (默认: 60)")
    parser.add_argument("--surrogate_policy", type=str,
                        default="mono_replicated_4pol",
                        choices=["mono_replicated_4pol"],
                        help="surrogate 策略 (默认: mono_replicated_4pol)")
    parser.add_argument("--dry_run", action="store_true",
                        help="仅处理少量样本")
    parser.add_argument("--max_frames_per_class", type=int, default=2,
                        help="dry_run: 每类最多处理帧数 (默认: 2)")
    parser.add_argument("--max_pulses_per_frame", type=int, default=5,
                        help="dry_run: 每帧最多处理脉冲数 (默认: 5)")
    args = parser.parse_args()

    # ── 路径设置 ──
    data_root = os.path.join(PROJ_ROOT, args.data_root)
    out_dir = os.path.join(PROJ_ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print("  build_measured_hrrp_tokens.py")
    print("  策略: mono-replicated 4-pol surrogate")
    print(f"  data_root: {data_root}")
    print(f"  out_dir:   {out_dir}")
    print(f"  target_len: {args.target_len}")
    print(f"  top_k:      {args.top_k}")
    print(f"  dry_run:    {args.dry_run}")
    print("=" * 70)

    # ── 1. 扫描所有 npz ──
    npz_pattern = os.path.join(data_root, "**", "*.npz")
    npz_files = sorted(glob.glob(npz_pattern, recursive=True))
    print(f"\n找到 {len(npz_files)} 个 .npz 文件")

    if not npz_files:
        print("ERROR: 未找到任何 .npz 文件。请检查 --data_root。")
        sys.exit(1)

    # ── 2. 收集所有处理任务 ──
    all_tasks = []  # list of dicts
    file_errors = []

    print("\n扫描 npz 文件并构建任务列表...")
    for npz_path in tqdm(npz_files, desc="Scanning npz"):
        try:
            # 获取相对路径以提取 class 和 split
            rel_path = os.path.relpath(npz_path, data_root)
            parts = Path(rel_path).parts  # e.g. ("cesna", "train", "im1.npz")
            frame_stem = Path(npz_path).stem  # e.g. "im1", "d715_8000_9022"

            # 快速读取元数据 (mmap_mode 只读 metadata)
            with np.load(npz_path, allow_pickle=True) as data:
                # aircraft_class 是 scalar string
                aircraft_class_raw = data["aircraft_class"]
                if isinstance(aircraft_class_raw, np.ndarray) and aircraft_class_raw.dtype.kind == "U":
                    class_name = str(aircraft_class_raw.item()).lower().strip()
                elif isinstance(aircraft_class_raw, (str, bytes)):
                    class_name = str(aircraft_class_raw).lower().strip()
                else:
                    class_name = str(aircraft_class_raw).lower().strip()

                hrrp_mag = data["hrrp_mag"]
                hrrp_complex = data["hrrp_complex"]
                n_range_bins, n_pulses = hrrp_mag.shape

                isar_source = None
                if "isar_source" in data:
                    isar_source_raw = data["isar_source"]
                    if isinstance(isar_source_raw, np.ndarray) and isar_source_raw.dtype.kind == "U":
                        isar_source = str(isar_source_raw.item())
                    else:
                        isar_source = str(isar_source_raw)

            is_snr = "snr" in class_name
            label = class_name_to_label(class_name)
            split = infer_split(class_name, frame_stem)

            for p in range(n_pulses):
                all_tasks.append({
                    "npz_path": npz_path,
                    "rel_path": rel_path,
                    "frame_stem": frame_stem,
                    "class_name": class_name,
                    "label": label,
                    "split": split,
                    "pulse_index": p,
                    "n_range_bins": n_range_bins,
                    "is_snr": is_snr,
                    "isar_source": isar_source,
                })

        except Exception as e:
            file_errors.append({"npz_path": npz_path, "error": str(e)})
            print(f"  WARNING: 加载失败 {npz_path}: {e}")

    print(f"总任务数 (pulses): {len(all_tasks)}")
    if file_errors:
        print(f"加载失败文件: {len(file_errors)}")
        for fe in file_errors:
            print(f"  - {fe['npz_path']}: {fe['error']}")

    if not all_tasks:
        print("ERROR: 没有可处理的任务。退出。")
        sys.exit(1)

    # ── 3. Dry-run 模式: 限制任务数量 ──
    dry_samples_for_pdf = {}  # class_name -> list of (signal, pos, amp, mask, sample_id)

    if args.dry_run:
        print(f"\n[Dry-run] 限制每类 {args.max_frames_per_class} 帧, "
              f"每帧 {args.max_pulses_per_frame} 脉冲")
        # 分组: class → frame_stem → tasks
        class_frame_tasks = {}
        for t in all_tasks:
            c = t["class_name"]
            if "snr" in c:
                continue  # dry-run 只展示 cesna/d715/yak 姿态数据
            base = c  # cesna, d715, yak
            if base not in class_frame_tasks:
                class_frame_tasks[base] = {}
            fs = t["frame_stem"]
            if fs not in class_frame_tasks[base]:
                class_frame_tasks[base][fs] = []
            class_frame_tasks[base][fs].append(t)

        limited_tasks = []
        for base_cls in ["cesna", "d715", "yak"]:
            if base_cls not in class_frame_tasks:
                continue
            frame_dict = class_frame_tasks[base_cls]
            frame_names = sorted(frame_dict.keys())
            for fn in frame_names[:args.max_frames_per_class]:
                frame_tasks = frame_dict[fn]
                limited_tasks.extend(frame_tasks[:args.max_pulses_per_frame])

        all_tasks = limited_tasks
        print(f"Dry-run 任务数: {len(all_tasks)}")

        if not all_tasks:
            print("ERROR: dry-run 无可用任务。退出。")
            sys.exit(1)

    # ── 4. 处理所有脉冲 ──
    N = len(all_tasks)
    K = args.top_k

    tokens = np.zeros((N, K, 7), dtype=np.float32)
    masks = np.zeros((N, K), dtype=bool)
    labels = np.zeros(N, dtype=np.int64)

    # CSV 列
    sample_rows = []
    stats_rows = []

    # 缓存已读取的 npz 文件，避免重复加载
    npz_cache = {}

    print(f"\n处理 {N} 个脉冲...")
    pulse_errors = []

    for idx, task in enumerate(tqdm(all_tasks, desc="Processing pulses")):
        npz_path = task["npz_path"]
        p = task["pulse_index"]
        frame_stem = task["frame_stem"]
        class_name = task["class_name"]

        try:
            # load from cache or disk
            if npz_path not in npz_cache:
                npz_cache[npz_path] = np.load(npz_path, allow_pickle=True)
                # limit cache size
                if len(npz_cache) > 8:
                    oldest_key = next(iter(npz_cache.keys()))
                    npz_cache.pop(oldest_key, None)

            npz_data = npz_cache[npz_path]
            hrrp_mag_col = npz_data["hrrp_mag"][:, p]     # [n_range_bins]
            hrrp_complex_col = npz_data["hrrp_complex"][:, p]  # [n_range_bins]

            orig_len = len(hrrp_mag_col)

            # ── Preprocess ──
            x_proc = preprocess_mono_hrrp(hrrp_mag_col, args.target_len)
            post_l2_norm = float(np.linalg.norm(x_proc))

            # ── Peak detection ──
            # detect_peaks expects preprocessed signal
            peak_pos, peak_amp, peak_mask = detect_peaks(x_proc, method="topk", K=K)

            # ── Build 7D tokens ──
            token_7d, mask_7d = build_mono_surrogate_tokens(x_proc, top_k=K)

            # ── Store ──
            tokens[idx] = token_7d
            masks[idx] = mask_7d
            labels[idx] = task["label"]

            # ── sample_id ──
            sample_id = f"{class_name}_{frame_stem}_p{p:04d}"

            # ── CSV stats ──
            valid_peaks = mask_7d.sum()
            if valid_peaks > 0:
                peak_amps_valid = peak_amp[mask_7d]
                peak_pos_valid = peak_pos[mask_7d]
                peak_amp_mean = float(np.mean(peak_amps_valid))
                peak_amp_std = float(np.std(peak_amps_valid))
                peak_amp_min = float(np.min(peak_amps_valid))
                peak_amp_max = float(np.max(peak_amps_valid))
                peak_pos_min = float(np.min(peak_pos_valid))
                peak_pos_max = float(np.max(peak_pos_valid))
            else:
                peak_amp_mean = peak_amp_std = peak_amp_min = peak_amp_max = 0.0
                peak_pos_min = peak_pos_max = 0.0

            # mag vs complex max diff
            mag = np.abs(hrrp_mag_col)
            comp_abs = np.abs(hrrp_complex_col)
            mag_vs_complex_max_diff = float(np.max(np.abs(mag - comp_abs)))

            snr_db = extract_snr_db(frame_stem)

            sample_rows.append({
                "sample_id": sample_id,
                "class_name": class_name,
                "label": task["label"],
                "split": task["split"],
                "source_npz": os.path.relpath(npz_path, PROJ_ROOT),
                "pulse_index": p,
                "range_bins_original": orig_len,
                "target_len": args.target_len,
                "surrogate_policy": args.surrogate_policy,
                "is_snr_subset": task["is_snr"],
                "snr_db": snr_db,
            })

            stats_rows.append({
                "class_name": class_name,
                "source_npz": os.path.relpath(npz_path, PROJ_ROOT),
                "pulse_index": p,
                "orig_len": orig_len,
                "target_len": args.target_len,
                "post_l2_norm": post_l2_norm,
                "num_valid_peaks": valid_peaks,
                "peak_amp_mean": peak_amp_mean,
                "peak_amp_std": peak_amp_std,
                "peak_amp_min": peak_amp_min,
                "peak_amp_max": peak_amp_max,
                "peak_pos_min": peak_pos_min,
                "peak_pos_max": peak_pos_max,
                "mag_vs_complex_max_diff": mag_vs_complex_max_diff,
            })

        except Exception as e:
            pulse_errors.append({
                "idx": idx,
                "npz": npz_path,
                "pulse": p,
                "error": str(e),
            })
            # zero-fill
            tokens[idx] = 0.0
            masks[idx] = False
            labels[idx] = -1

    # ── 清理 npz 缓存 ──
    for v in npz_cache.values():
        try:
            v.close()
        except Exception:
            pass
    npz_cache.clear()

    if pulse_errors:
        print(f"\n处理错误: {len(pulse_errors)}")
        for pe in pulse_errors[:20]:
            print(f"  [{pe['idx']}] {pe['npz']} pulse={pe['pulse']}: {pe['error']}")
        if len(pulse_errors) > 20:
            print(f"  ... 共 {len(pulse_errors)} 个, 仅显示前 20")

    # ── 5. 保存输出 ──
    print(f"\n保存输出到 {out_dir} ...")

    tokens_path = os.path.join(out_dir, "mono_surrogate_tokens.npy")
    masks_path = os.path.join(out_dir, "mono_surrogate_mask.npy")
    labels_path = os.path.join(out_dir, "labels_int64.npy")
    index_path = os.path.join(out_dir, "sample_index.csv")

    np.save(tokens_path, tokens)
    np.save(masks_path, masks)
    np.save(labels_path, labels)

    print(f"  tokens: {tokens_path}  shape={tokens.shape}  dtype={tokens.dtype}")
    print(f"  mask:   {masks_path}  shape={masks.shape}  dtype={masks.dtype}")
    print(f"  labels: {labels_path}  shape={labels.shape}  dtype={labels.dtype}")

    # ── sample_index.csv ──
    df_index = pd.DataFrame(sample_rows)
    df_index.to_csv(index_path, index=False)
    print(f"  index:  {index_path}  rows={len(df_index)}")

    # ── Stats CSV ──
    df_stats = pd.DataFrame(stats_rows)
    if args.dry_run:
        stats_csv_name = "measured_hrrp_token_dryrun_stats.csv"
    else:
        stats_csv_name = "measured_hrrp_token_stats.csv"
    stats_csv_path = os.path.join(out_dir, stats_csv_name)
    df_stats.to_csv(stats_csv_path, index=False)
    print(f"  stats:  {stats_csv_path}")

    print("\n[Statistics]")
    print(f"  Total samples:          {N}")
    print(f"  Valid labels (>= 0):    {(labels >= 0).sum()}")
    print(f"  Classes:                {np.bincount(labels[labels >= 0].astype(int))}")
    print(f"  Valid peaks (avg):      {masks.sum(axis=1).mean():.1f}")
    print(f"  Valid peaks (min/max):  {masks.sum(axis=1).min()}/{masks.sum(axis=1).max()}")

    # ── 7. YAML decision file ──
    yaml_dir = os.path.join(PROJ_ROOT, "reports", "measured", "audit")
    os.makedirs(yaml_dir, exist_ok=True)
    yaml_path = os.path.join(yaml_dir, "measured_hrrp_mono_surrogate_decision.yaml")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    yaml_content = f"""# Generated by build_measured_hrrp_tokens.py
# Timestamp: {timestamp}
decision: use_mono_replicated_4pol_surrogate
reason:
  - measured HRRP has single-channel magnitude only
  - simulation HRRP graph encoder expects 7D peak tokens with 4 polarization amplitude dimensions
  - retraining a new simulation checkpoint is outside the current measured validation scope
token_fill_rule:
  dim0: range_bin_norm
  dim1: mono_amp
  dim2: mono_amp
  dim3: mono_amp
  dim4: mono_amp
  dim5: mono_amp
  dim6: mono_amp
preprocessing_required:
  - abs
  - centroid_align
  - resize_or_pad_to_512
  - log1p_10x
  - l2_normalize
status: accepted_for_measured_transfer_v1
caveat: "This is a schema-compatible surrogate, not a true four-polarization measurement."
build_metadata:
  total_pulses_processed: {N}
  target_len: {args.target_len}
  top_k: {args.top_k}
  surrogate_policy: {args.surrogate_policy}
  dry_run: {args.dry_run}
  output_tokens_shape: {list(tokens.shape)}
  output_mask_shape: {list(masks.shape)}
  error_count: {len(pulse_errors)}
  file_error_count: {len(file_errors)}
"""

    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)
    print(f"\n  YAML decision: {yaml_path}")

    # ── 8. 完成 ──
    print("\n" + "=" * 70)
    print("  build_measured_hrrp_tokens.py 完成")
    print(f"  共处理 {N} 个脉冲, 错误 {len(pulse_errors)} 个")
    print("=" * 70)


if __name__ == "__main__":
    main()
