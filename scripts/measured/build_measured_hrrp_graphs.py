#!/usr/bin/env python3
"""
从实测 mono-surrogate HRRP token 构建 PyG 散射图 (.pt 文件)。

复用 sim 图形构造器 `build_one_graph()`（来自 scripts/graphs/build_hrrp_graphs.py）。
实测数据没有 theta/phi/pose_key 真值，使用占位值填充 sim 必须的字段。

用法:
  python3 scripts/measured/build_measured_hrrp_graphs.py \
      --token_path data/processed/measured/hrrp_tokens/mono_surrogate_tokens.npy \
      --mask_path  data/processed/measured/hrrp_tokens/mono_surrogate_mask.npy \
      --label_path data/processed/measured/hrrp_tokens/labels_int64.npy \
      --sample_index data/processed/measured/hrrp_tokens/sample_index.csv

Output:
  - .pt graph files in data/processed/measured/graphs/hrrp_mono_surrogate/
  - reports/measured/audit/measured_hrrp_graph_build_manifest.csv
  - reports/measured/audit/measured_hrrp_graph_tensor_stats.csv
"""

import argparse
import importlib.util
import math
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch_geometric
from torch_geometric.data import Data
from tqdm import tqdm

# ========== 项目根路径 ==========

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJ not in sys.path:
    sys.path.insert(0, PROJ)

# ========== 导入核心函数：优先 importlib，失败则用本地副本 ==========

_build_one_graph = None
_resolve_edge_type = None

_SIM_GRAPH_PATH = os.path.join(PROJ, "scripts", "graphs", "build_hrrp_graphs.py")

try:
    spec = importlib.util.spec_from_file_location("build_hrrp_graphs", _SIM_GRAPH_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _build_one_graph = mod.build_one_graph
    _resolve_edge_type = mod.resolve_edge_type
    print(f"[importlib] 已从 {_SIM_GRAPH_PATH} 加载 build_one_graph 和 resolve_edge_type")
except Exception as e:
    print(f"[importlib] 加载失败 ({e})，使用本地副本")


# ========== 边类型常量（与 sim builder 一致）==========

EDGE_SELF   = 0
EDGE_KNN    = 1
EDGE_ORDER1 = 2
EDGE_ORDER2 = 3
EDGE_GLOBAL = 4
EDGE_TYPE_PRIORITY = {
    EDGE_SELF: 0, EDGE_GLOBAL: 1, EDGE_ORDER1: 2, EDGE_ORDER2: 3, EDGE_KNN: 4,
}
K_KNN = 4


# ========== 本地定义（当 importlib 不可用时的 fallback）==========

def resolve_edge_type(existing, new_type):
    """优先级高的 edge type 覆盖优先级低的。"""
    if existing is None:
        return new_type
    existing_prio = EDGE_TYPE_PRIORITY.get(existing, 99)
    new_prio = EDGE_TYPE_PRIORITY.get(new_type, 99)
    return existing if existing_prio <= new_prio else new_type


# 注意：如果 importlib 成功，下面的函数不会被调用。
# 但保留此副本以确保脚本在没有 sim builder 可导入时也能独立运行。

def _local_build_one_graph(peak_tokens_60, peak_mask_60, meta):
    """
    从单个 HRRP 样本构建散射图。

    返回 (Data, is_valid, error_msg) 或 (None, False, error_msg)。
    """
    # 1. 只取有效 peak
    valid = peak_mask_60.astype(bool)
    valid_peaks = peak_tokens_60[valid]  # [N, 7]
    N = valid_peaks.shape[0]

    if N == 0:
        return None, False, "no valid peaks"

    # 2. 按 range coordinate (dim 0) 排序
    sort_idx = np.argsort(valid_peaks[:, 0])
    valid_peaks = valid_peaks[sort_idx]

    # 3. 加 global node
    global_node = valid_peaks.mean(axis=0, keepdims=True)  # [1, 7]
    x = np.concatenate([valid_peaks, global_node], axis=0)  # [N+1, 7]
    global_idx = N  # global node 在最后

    # 4. 边构建
    edges = {}  # (u,v) -> edge_type

    # self-loops
    for i in range(N + 1):
        edges[(i, i)] = EDGE_SELF

    # kNN over range coordinate (dim 0)
    if N > 1:
        k = min(K_KNN, N - 1)
        range_coords = x[:N, 0]  # [N]
        for i in range(N):
            dists = np.abs(range_coords - range_coords[i])
            dists[i] = np.inf  # 排除自身
            neighbors = np.argpartition(dists, k)[:k]
            for j in neighbors:
                u, v = int(i), int(j)
                edges[(u, v)] = resolve_edge_type(edges.get((u, v)), EDGE_KNN)

    # order edges
    for i in range(N - 1):
        edges[(i, i + 1)] = resolve_edge_type(edges.get((i, i + 1)), EDGE_ORDER1)
        edges[(i + 1, i)] = resolve_edge_type(edges.get((i + 1, i)), EDGE_ORDER1)
    for i in range(N - 2):
        edges[(i, i + 2)] = resolve_edge_type(edges.get((i, i + 2)), EDGE_ORDER2)
        edges[(i + 2, i)] = resolve_edge_type(edges.get((i + 2, i)), EDGE_ORDER2)

    # global edges: global <-> all valid peaks
    for i in range(N):
        edges[(global_idx, i)] = resolve_edge_type(edges.get((global_idx, i)), EDGE_GLOBAL)
        edges[(i, global_idx)] = resolve_edge_type(edges.get((i, global_idx)), EDGE_GLOBAL)

    # 5. 转为 edge_index, edge_attr, edge_type
    edge_list = sorted(edges.keys())  # 按 (u,v) 排序
    edge_index = np.array([[u for u, v in edge_list],
                           [v for u, v in edge_list]], dtype=np.int64)
    edge_type = np.array([edges[k] for k in edge_list], dtype=np.int64)

    # 6. 边属性
    num_edges = len(edge_list)
    edge_attr = np.zeros((num_edges, 8), dtype=np.float32)
    for ei, (u, v) in enumerate(edge_list):
        xu, xv = x[u], x[v]
        dr = float(xv[0] - xu[0])          # dim 0 = range
        edge_attr[ei, 0] = dr
        edge_attr[ei, 1] = abs(dr)
        edge_attr[ei, 2] = 1.0              # exp(-|dr|/tau) — 归一化时填充
        edge_attr[ei, 3] = float(xv[5] - xu[5])  # dim 5 = amp_mean
        ratio = math.log(max(abs(xv[5]), 1e-8) / max(abs(xu[5]), 1e-8))
        edge_attr[ei, 4] = ratio
        edge_attr[ei, 5] = float(xv[6] - xu[6])  # dim 6 = amp_max
        edge_attr[ei, 6] = 1.0 if dr >= 0 else 0.0  # same direction flag
        edge_attr[ei, 7] = float(edge_type[ei])

    # 7. 检查合法性
    if np.any(~np.isfinite(x)):
        return None, False, "NaN/Inf in node features"
    if np.any(~np.isfinite(edge_attr)):
        return None, False, "NaN/Inf in edge_attr"
    if edge_index.max() >= N + 1 or edge_index.min() < 0:
        return None, False, "edge_index out of bounds"

    # 8. 构建 PyG Data
    row = meta
    data = Data(
        x=torch.from_numpy(x.copy()).float(),
        edge_index=torch.from_numpy(edge_index).long(),
        edge_attr=torch.from_numpy(edge_attr.copy()).float(),
        edge_type=torch.from_numpy(edge_type).long(),
        y=torch.tensor(int(row["class_id"]), dtype=torch.long),
        sample_id=str(row["sample_id"]),
        pose_key=str(row["pose_key"]),
        class_id=int(row["class_id"]),
        class_name=str(row["class_name"]),
        theta=int(row["theta"]),
        phi=int(row["phi_int"]),
        phi_raw=float(row["phi_raw"]),
        instance_id=int(row["instance_id"]),
        class_split=str(row["class_split"]),
        phi_split=str(row["phi_split"]),
        hard_split=str(row["hard_split"]),
        modality="HRRP",
        num_valid_peaks=N,
        global_node_idx=global_idx,
    )
    return data, True, ""


# ========== 派发：优先 importlib 版本，否则用本地副本 ==========

if _build_one_graph is not None:
    build_one_graph = _build_one_graph
    resolve_edge_type = _resolve_edge_type  # 覆盖本地定义
    print("[graph] 使用 importlib 加载的 build_one_graph")
else:
    build_one_graph = _local_build_one_graph
    print("[graph] 使用本地副本 build_one_graph")


# ========== main ==========

def main():
    parser = argparse.ArgumentParser(
        description="从实测 mono-surrogate HRRP token 构建 PyG 散射图")
    parser.add_argument("--token_path", type=str, required=True,
                        help="mono_surrogate_tokens.npy 路径 [N, 60, 7]")
    parser.add_argument("--mask_path", type=str, required=True,
                        help="mono_surrogate_mask.npy 路径 [N, 60]")
    parser.add_argument("--label_path", type=str, required=True,
                        help="labels_int64.npy 路径 [N]")
    parser.add_argument("--sample_index", type=str, required=True,
                        help="sample_index.csv 路径（来自 token builder）")
    parser.add_argument("--out_dir", type=str,
                        default=os.path.join(PROJ, "data", "processed", "measured",
                                             "graphs", "hrrp_mono_surrogate"),
                        help="输出 .pt 文件目录")
    parser.add_argument("--report_dir", type=str,
                        default=os.path.join(PROJ, "reports", "measured", "audit"),
                        help="审计报告输出目录")
    args = parser.parse_args()

    print("=" * 70)
    print("实测 HRRP 散射图构建器 (mono-surrogate)")
    print("=" * 70)

    # -------- 验证输入文件 --------
    for path, name in [
        (args.token_path, "token_path"),
        (args.mask_path, "mask_path"),
        (args.label_path, "label_path"),
        (args.sample_index, "sample_index"),
    ]:
        if not os.path.isfile(path):
            print(f"[ERROR] {name} 不存在: {path}")
            sys.exit(1)
        print(f"  {name}: {path}")

    # -------- 加载数据 --------
    print("\n加载数据...")
    tokens = np.load(args.token_path, mmap_mode="r")
    masks = np.load(args.mask_path, mmap_mode="r")
    labels = np.load(args.label_path, mmap_mode="r")
    sample_df = pd.read_csv(args.sample_index)

    N_total = tokens.shape[0]
    print(f"  tokens: {tokens.shape} {tokens.dtype}")
    print(f"  masks:  {masks.shape} {masks.dtype}")
    print(f"  labels: {labels.shape} {labels.dtype}")
    print(f"  sample_index: {len(sample_df)} rows")
    print(f"  sample_index columns: {sample_df.columns.tolist()}")

    # 基本一致性校验
    if tokens.shape[0] != len(sample_df):
        print(f"[WARNING] tokens 数量 ({tokens.shape[0]}) 与 sample_index 行数"
              f" ({len(sample_df)}) 不一致")
    if labels.shape[0] != tokens.shape[0]:
        print(f"[ERROR] labels 数量 ({labels.shape[0]}) 与 tokens 数量"
              f" ({tokens.shape[0]}) 不一致")
        sys.exit(1)
    if masks.shape[0] != tokens.shape[0]:
        print(f"[ERROR] masks 数量 ({masks.shape[0]}) 与 tokens 数量"
              f" ({tokens.shape[0]}) 不一致")
        sys.exit(1)

    # 确保 sample_index 行序与 token 数组一致（token builder 保证逐样本对齐）
    N = min(tokens.shape[0], len(sample_df))

    # -------- 准备输出目录 --------
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)
    print(f"\n输出目录: {args.out_dir}")
    print(f"报告目录: {args.report_dir}")

    # -------- 构建图 --------
    manifest_rows = []
    tensor_stats_rows = []
    failure_count = 0
    success_count = 0

    print(f"\n开始构建图 (共 {N} 个样本)...")
    for i in tqdm(range(N), desc="building graphs"):
        row = sample_df.iloc[i]
        sample_id = row["sample_id"]
        label = int(labels[i])

        # 构建 meta dict（含实测 placeholder 字段）
        meta = {
            "sample_id": str(sample_id),
            "class_id": label,
            "class_name": str(row["class_name"]),
            "pose_key": str(sample_id),               # placeholder
            "theta": 0,                                 # placeholder
            "phi_int": 0,                               # placeholder
            "phi_raw": 0.0,                             # placeholder
            "instance_id": i,                           # 用数组索引作为 instance_id
            "class_split": "snr" if bool(row.get("is_snr_subset", False)) else "seen",
            "phi_split": "train" if str(row.get("split", "")).startswith("train") else "test",
            "hard_split": str(row.get("split", "")),
        }

        # 调用核心图构建函数
        token_i = tokens[i].copy()
        mask_i = masks[i].copy()
        data, ok, err_msg = build_one_graph(token_i, mask_i, meta)

        if not ok:
            failure_count += 1
            manifest_rows.append({
                "sample_id": sample_id,
                "graph_path": "",
                "graph_valid": False,
                "num_nodes": 0,
                "num_edges": 0,
                "class_name": meta["class_name"],
                "split": meta["hard_split"],
                "source_npz": row.get("source_npz", ""),
                "pulse_index": row.get("pulse_index", -1),
                "error": err_msg,
            })
            tensor_stats_rows.append({
                "sample_id": sample_id,
                "class_name": meta["class_name"],
                "split": meta["hard_split"],
                "num_nodes": 0,
                "num_edges": 0,
                "node_dim": 0,
                "edge_dim": 0,
                "x_min": np.nan, "x_max": np.nan,
                "x_has_nan": True, "x_has_inf": True,
                "edge_attr_min": np.nan, "edge_attr_max": np.nan,
                "edge_attr_has_nan": True, "edge_attr_has_inf": True,
                "num_valid_peaks": 0,
            })
            continue

        # 添加实测特定元数据
        data.surrogate_policy = "mono_replicated_4pol"
        data.schema_version = "sim_hrrp_peak_top60_v2_mono_surrogate"
        data.source_npz = str(row.get("source_npz", ""))
        data.pulse_index = int(row.get("pulse_index", -1))
        data.frame_id = data.source_npz.split("/")[-1].replace(".npz", "") if data.source_npz else str(sample_id)
        data.split = str(row.get("split", ""))
        data.is_snr = bool(row.get("is_snr_subset", False))

        # 保存
        graph_path = os.path.join(args.out_dir, f"{sample_id}.pt")
        torch.save(data, graph_path)
        success_count += 1

        # 记录 manifest 行
        manifest_rows.append({
            "sample_id": sample_id,
            "graph_path": graph_path,
            "graph_valid": True,
            "num_nodes": data.x.shape[0],
            "num_edges": data.edge_index.shape[1],
            "class_name": meta["class_name"],
            "split": meta["hard_split"],
            "source_npz": data.source_npz,
            "pulse_index": data.pulse_index,
            "error": "",
        })

        # 记录 tensor 统计
        x_np = data.x.numpy()
        ea_np = data.edge_attr.numpy()
        tensor_stats_rows.append({
            "sample_id": sample_id,
            "class_name": meta["class_name"],
            "split": meta["hard_split"],
            "num_nodes": data.x.shape[0],
            "num_edges": data.edge_index.shape[1],
            "node_dim": data.x.shape[1],
            "edge_dim": data.edge_attr.shape[1],
            "x_min": float(x_np.min()),
            "x_max": float(x_np.max()),
            "x_has_nan": bool(np.any(np.isnan(x_np))),
            "x_has_inf": bool(np.any(np.isinf(x_np))),
            "edge_attr_min": float(ea_np.min()),
            "edge_attr_max": float(ea_np.max()),
            "edge_attr_has_nan": bool(np.any(np.isnan(ea_np))),
            "edge_attr_has_inf": bool(np.any(np.isinf(ea_np))),
            "num_valid_peaks": data.num_valid_peaks,
        })

    # -------- 保存审计文件 --------
    print(f"\n成功: {success_count},  失败: {failure_count}")

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = os.path.join(args.report_dir,
                                 "measured_hrrp_graph_build_manifest.csv")
    manifest_df.to_csv(manifest_path, index=False)
    print(f"Manifest saved: {manifest_path}")

    tensor_stats_df = pd.DataFrame(tensor_stats_rows)
    tensor_stats_path = os.path.join(args.report_dir,
                                     "measured_hrrp_graph_tensor_stats.csv")
    tensor_stats_df.to_csv(tensor_stats_path, index=False)
    print(f"Tensor stats saved: {tensor_stats_path}")

    # -------- 汇总统计 --------
    print("\n" + "=" * 70)
    print("汇总统计")
    print("=" * 70)

    valid = manifest_df[manifest_df["graph_valid"]]
    print(f"  总样本数:      {N}")
    print(f"  成功图数:      {success_count}")
    print(f"  失败图数:      {failure_count}")

    # 每 class/split 图数
    if len(valid) > 0:
        print(f"\n  成功图 per class:")
        for cls_name, grp in valid.groupby("class_name"):
            print(f"    {cls_name}: {len(grp)}")

        print(f"\n  成功图 per split:")
        for split_name, grp in valid.groupby("split"):
            print(f"    {split_name}: {len(grp)}")

    # node_dim / edge_dim 一致性
    valid_tensor = tensor_stats_df[tensor_stats_df["num_nodes"] > 0]
    if len(valid_tensor) > 0:
        node_dims = valid_tensor["node_dim"].unique()
        edge_dims = valid_tensor["edge_dim"].unique()
        print(f"\n  node_dim 分布: {node_dims.tolist()} "
              + ("[OK]" if node_dims.tolist() == [7] else "[MISMATCH!]"))
        print(f"  edge_dim 分布: {edge_dims.tolist()} "
              + ("[OK]" if edge_dims.tolist() == [8] else "[MISMATCH!]"))

        # 节点数/边数分布
        print(f"\n  num_nodes:  min={valid_tensor['num_nodes'].min()}, "
              f"max={valid_tensor['num_nodes'].max()}, "
              f"mean={valid_tensor['num_nodes'].mean():.1f}")
        print(f"  num_edges:  min={valid_tensor['num_edges'].min()}, "
              f"max={valid_tensor['num_edges'].max()}, "
              f"mean={valid_tensor['num_edges'].mean():.1f}")

        # num_valid_peaks 分布
        peaks = valid_tensor["num_valid_peaks"]
        print(f"  num_valid_peaks: min={peaks.min()}, max={peaks.max()}, "
              f"mean={peaks.mean():.1f}, median={int(peaks.median())}")

        # 检查 NaN/Inf
        nan_nodes = valid_tensor["x_has_nan"].sum()
        inf_nodes = valid_tensor["x_has_inf"].sum()
        nan_edges = valid_tensor["edge_attr_has_nan"].sum()
        inf_edges = valid_tensor["edge_attr_has_inf"].sum()
        print(f"\n  节点 NaN: {nan_nodes}, Inf: {inf_nodes}")
        print(f"  边   NaN: {nan_edges}, Inf: {inf_edges}")

    # 检查 SNR 样本 split 是否正确
    if "is_snr_subset" in sample_df.columns:
        snr_rows = sample_df[sample_df["is_snr_subset"] == True]
        if len(snr_rows) > 0:
            non_snr_test = snr_rows[snr_rows["split"] != "snr_test"]
            if len(non_snr_test) > 0:
                print(f"\n  [WARNING] {len(non_snr_test)} 个 SNR 样本 split 不是 snr_test:")
                for _, r in non_snr_test.head(10).iterrows():
                    print(f"    {r['sample_id']}: split={r['split']}")
            else:
                print(f"\n  [OK] 所有 {len(snr_rows)} 个 SNR 样本 split 均为 snr_test")

    # 失败原因分布
    if failure_count > 0:
        failed = manifest_df[~manifest_df["graph_valid"]]
        print(f"\n  失败原因分布:")
        for err, cnt in failed["error"].value_counts().items():
            print(f"    {err}: {cnt}")

    print("\n\n完毕。")


if __name__ == "__main__":
    main()
