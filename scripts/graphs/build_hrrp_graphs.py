#!/usr/bin/env python3
"""
HRRP scattering-response graph builder.

从 HRRP peak token 缓存构建 PyG 散射图，保存为 .pt 文件。
只使用有效 peak，不把 padding peak 当节点。

用法:
  conda run -n hrrpAndIsar python3 scripts/graphs/build_hrrp_graphs.py --debug
  conda run -n hrrpAndIsar python3 scripts/graphs/build_hrrp_graphs.py --stratified
  conda run -n hrrpAndIsar python3 scripts/graphs/build_hrrp_graphs.py --full
"""

import argparse, os, sys, json, math, shutil
from pathlib import Path
from collections import defaultdict, Counter

# 修复 conda 环境 GLIBCXX 问题
if "LD_LIBRARY_PATH" not in os.environ:
    conda_lib = os.path.expanduser("~/anaconda3/envs/hrrpAndIsar/lib")
    if os.path.isdir(conda_lib):
        os.environ["LD_LIBRARY_PATH"] = conda_lib + ":" + os.environ.get("LD_LIBRARY_PATH", "")

import numpy as np, pandas as pd
import torch
import torch_geometric
from torch_geometric.data import Data

# ======== 路径配置 ========

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CACHE_DIR = os.path.join(PROJ, "data", "processed", "cache")
PEAK_TOKENS_PATH = os.path.join(CACHE_DIR, "p2_peak_top60_v2.npy")
PEAK_MASK_PATH   = os.path.join(CACHE_DIR, "p2_peak_top60_mask.npy")
LABELS_PATH      = os.path.join(CACHE_DIR, "labels_int64.npy")

MANIFEST_PATH = os.path.join(PROJ, "data", "processed", "raga", "unified_manifest.parquet")
GRAPH_OUT_DIR = os.path.join(PROJ, "data", "processed", "raga", "graphs", "hrrp")
INDEX_PATH    = os.path.join(PROJ, "data", "processed", "raga", "graphs", "hrrp_graph_index.parquet")
NORMALIZER_PATH = os.path.join(PROJ, "data", "processed", "raga", "normalizers", "hrrp_graph_normalizer.json")
REPORT_PATH    = os.path.join(PROJ, "reports", "raga", "hrrp_graph_report.md")
INVALID_PATH   = os.path.join(PROJ, "reports", "raga", "hrrp_invalid_graphs.csv")
DEBUG_SAMPLES  = os.path.join(PROJ, "reports", "raga", "hrrp_graph_debug_samples.csv")

# ======== 常量 ========

EDGE_SELF   = 0
EDGE_KNN    = 1
EDGE_ORDER1 = 2
EDGE_ORDER2 = 3
EDGE_GLOBAL = 4
# 优先级: self > global > order1 > order2 > knn
EDGE_TYPE_PRIORITY = {EDGE_SELF: 0, EDGE_GLOBAL: 1, EDGE_ORDER1: 2, EDGE_ORDER2: 3, EDGE_KNN: 4}

K_KNN = 4


def make_pose_key(cid, theta, phi_int):
    return f"c{cid:02d}_t{theta:03d}_p{phi_int:03d}"


# ======== 图构建 ========

def build_one_graph(peak_tokens_60, peak_mask_60, meta):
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
    # 更新原始索引映射（order edges 基于排序后索引）

    # 3. 加 global node
    # 简单版：用 valid peak 均值作为 global node 初始化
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

    # global edges: global ↔ all valid peaks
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


def resolve_edge_type(existing, new_type):
    """优先级高的 edge type 覆盖优先级低的。"""
    if existing is None:
        return new_type
    existing_prio = EDGE_TYPE_PRIORITY.get(existing, 99)
    new_prio = EDGE_TYPE_PRIORITY.get(new_type, 99)
    return existing if existing_prio <= new_prio else new_type


# ======== 归一化 ========

def compute_normalizers(index_df, train_graph_dir, mode="train"):
    """从 train split 图计算 node/edge 归一化统计量.
    mode="train": 只用 hard_split==train；fallback 时用全部可用图."""
    valid_df = index_df[index_df["graph_valid"]]
    train_df = valid_df[valid_df["hard_split"] == "train"]
    if mode != "train" or len(train_df) == 0:
        train_df = valid_df
        print(f"  [fallback] 使用全部 {len(train_df)} 个图计算归一化")
    else:
        print(f"  计算归一化统计量: {len(train_df)} train graphs")

    node_dims = []
    node_acc = []
    edge_dims = []
    edge_acc = []
    abs_dr_all = []

    for _, row in train_df.iterrows():
        path = os.path.join(train_graph_dir, f"{row['sample_id']}.pt")
        if not os.path.exists(path):
            continue
        data = torch.load(path, weights_only=False)
        node_acc.append(data.x.numpy())
        edge_acc.append(data.edge_attr.numpy())
        abs_dr_all.append(np.abs(data.edge_attr[:, 0].numpy()))

    all_nodes = np.concatenate(node_acc, axis=0)
    all_edges = np.concatenate(edge_acc, axis=0)
    all_abs_dr = np.concatenate(abs_dr_all, axis=0)

    tau = float(np.median(all_abs_dr[all_abs_dr > 0])) if len(all_abs_dr) > 0 else 0.1

    stats = {
        "tau_distance": tau if tau > 0 else 0.1,
        "node_median": all_nodes.mean(axis=0).tolist(),  # 用 mean 代替 median（数值稳定）
        "node_mad": (np.abs(all_nodes - all_nodes.mean(axis=0, keepdims=True))
                     .mean(axis=0).tolist()),
        "edge_median": all_edges.mean(axis=0).tolist(),
        "edge_mad": (np.abs(all_edges - all_edges.mean(axis=0, keepdims=True))
                     .mean(axis=0).tolist()),
        "node_dim": int(all_nodes.shape[1]),
        "edge_dim": int(all_edges.shape[1]),
    }
    return stats


def apply_normalization(data, norm):
    """就地归一化 node 和 edge_attr（更新 exp(-|dr|/tau) 和 edge_type_float）"""
    tau = norm["tau_distance"]
    node_median = np.array(norm["node_median"])
    node_mad = np.array(norm["node_mad"])
    edge_median = np.array(norm["edge_median"])
    edge_mad = np.array(norm["edge_mad"])

    # 归一化 node features
    x = data.x.numpy()
    x_norm = (x - node_median) / (node_mad + 1e-8)
    data.x = torch.from_numpy(x_norm.astype(np.float32))

    # 归一化 edge_attr (dim 0,1,3,4,5) — 保留 dim 2 (exp kernel) 和 dim 7 (edge_type)
    ea = data.edge_attr.numpy()
    ea_norm = ea.copy()
    for d in [0, 1, 3, 4, 5]:
        ea_norm[:, d] = (ea[:, d] - edge_median[d]) / (edge_mad[d] + 1e-8)
    # 填充 exp(-|dr|/tau)
    ea_norm[:, 2] = np.exp(-np.abs(ea_norm[:, 0]) / max(tau, 0.01))
    # edge_type_float 保留
    ea_norm[:, 7] = ea[:, 7]
    data.edge_attr = torch.from_numpy(ea_norm.astype(np.float32))

    return data


# ======== 报告生成 ========

def generate_report(index_df, invalid_records, norm_stats):
    """生成图形统计报告."""
    valid = index_df[index_df["graph_valid"]].copy()
    lines = []

    def w(s=""):
        lines.append(s)

    w("# HRRP Scattering Graph 报告")
    w()

    n_total = len(index_df)
    n_valid = len(valid)
    n_invalid = n_total - n_valid

    w("## 基本统计")
    w()
    w(f"- Total HRRP records: {n_total}")
    w(f"- Success graphs: {n_valid}")
    w(f"- Failed graphs: {n_invalid}")
    w()

    w("## 节点数分布")
    w()
    node_counts = valid["num_nodes"].values
    w(f"- min: {node_counts.min()}")
    w(f"- max: {node_counts.max()}")
    w(f"- mean: {node_counts.mean():.1f}")
    w(f"- median: {np.median(node_counts):.0f}")
    w()

    w("## 边数分布")
    w()
    edge_counts = valid["num_edges"].values
    w(f"- min: {edge_counts.min()}")
    w(f"- max: {edge_counts.max()}")
    w(f"- mean: {edge_counts.mean():.1f}")
    w(f"- median: {np.median(edge_counts):.0f}")
    w()

    w("## num_valid_peaks 分布")
    w()
    peak_counts = valid["num_valid_peaks"].values
    w(f"- min: {peak_counts.min()}")
    w(f"- max: {peak_counts.max()}")
    w(f"- mean: {peak_counts.mean():.1f}")
    w(f"- median: {np.median(peak_counts):.0f}")
    w(f"- std: {peak_counts.std():.1f}")
    w()

    w("## Edge type 分布 (抽样统计)")
    w()
    type_counter = Counter()
    sample_graphs = valid.sample(min(200, n_valid))
    for _, row in sample_graphs.iterrows():
        path = os.path.join(GRAPH_OUT_DIR, f"{row['sample_id']}.pt")
        if os.path.exists(path):
            data = torch.load(path, weights_only=False)
            for t in data.edge_type.numpy():
                type_counter[int(t)] += 1
    type_names = {0: "self", 1: "knn", 2: "order1", 3: "order2", 4: "global"}
    for t in sorted(type_counter.keys()):
        w(f"- {type_names.get(t, 'unknown')} ({t}): {type_counter[t]}")
    w()

    w("## NaN/Inf 检查")
    w()
    w(f"- node NaN: {valid['has_nan_node'].sum()}")
    w(f"- edge NaN: {valid['has_nan_edge'].sum()}")
    w()

    w("## split 分布")
    w()
    for s in ["train_class", "test_class"]:
        n = (valid["class_split"] == s).sum()
        w(f"- class_split={s}: {n}")
    w()
    for s in ["train_phi", "val_phi", "test_phi"]:
        n = (valid["phi_split"] == s).sum()
        w(f"- phi_split={s}: {n}")
    w()
    for s in ["train", "val", "test", "unused"]:
        n = (valid["hard_split"] == s).sum()
        w(f"- hard_split={s}: {n}")
    w()

    w("## 归一化统计量")
    w()
    w(f"- tau_distance: {norm_stats.get('tau_distance', 'N/A'):.6f}")
    w(f"- node_median (7 dims): {norm_stats.get('node_median', 'N/A')}")
    w(f"- node_mad (7 dims): {norm_stats.get('node_mad', 'N/A')}")
    w()

    w("## 异常样本 (top 20)")
    w()
    anom_parts = []
    for col in ["num_nodes", "num_edges"]:
        anom_parts.append(valid.nsmallest(5, col))
    anomalies = pd.concat(anom_parts).drop_duplicates(subset=["sample_id"]).head(20)
    for _, row in anomalies.iterrows():
        w(f"- {row['sample_id']}: nodes={row['num_nodes']}, edges={row['num_edges']}, "
          f"peaks={row['num_valid_peaks']}, class={row['class_name']}, "
          f"theta={row['theta']}, phi={row['phi']}")

    if n_invalid > 0:
        w()
        w("## 无效图")
        w()
        for rec in invalid_records[:30]:
            w(f"- {rec.get('sample_id', '?')}: {rec.get('error', '?')}")

    return "\n".join(lines)


# ======== main ========

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="只跑 100 个样本")
    parser.add_argument("--stratified", action="store_true", help="每类 100 个，共 1200")
    parser.add_argument("--full", action="store_true", help="全量 158520")
    parser.add_argument("--skip-exists", action="store_true", default=True,
                       help="跳过已存在的 graph")
    args = parser.parse_args()

    if not (args.debug or args.stratified or args.full):
        print("Usage: --debug | --stratified | --full")
        print("Running --debug by default...")
        args.debug = True

    os.makedirs(GRAPH_OUT_DIR, exist_ok=True)

    print("加载数据...")
    df = pd.read_parquet(MANIFEST_PATH)
    hrrp = df[df["modality"] == "HRRP"].copy()
    print(f"  HRRP manifest: {len(hrrp)} records")

    # 加载 peak cache (mmap)
    peak_tokens = np.load(PEAK_TOKENS_PATH, mmap_mode="r")
    peak_mask = np.load(PEAK_MASK_PATH, mmap_mode="r")
    labels_cache = np.load(LABELS_PATH, mmap_mode="r")
    print(f"  peak_tokens: {peak_tokens.shape}")
    print(f"  peak_mask: {peak_mask.shape}")

    # 选择处理范围
    if args.debug:
        # 从每个 hard_split 分层采样
        indices = []
        for split in ["train", "val", "test", "unused"]:
            split_idx = hrrp[hrrp["hard_split"] == split].index[:25].tolist()
            indices.extend(split_idx)
        if len(indices) < 100:
            indices = np.arange(min(100, len(hrrp)))
        else:
            indices = np.array(indices[:100])
        desc = "debug (100)"
    elif args.stratified:
        indices = []
        for cls in sorted(hrrp["class_name"].unique()):
            cls_idx = hrrp[hrrp["class_name"] == cls].index[:100].tolist()
            indices.extend(cls_idx)
        indices = np.array(indices)
        desc = f"stratified ({len(indices)})"
    else:
        indices = np.arange(len(hrrp))
        desc = "full"

    hrrp_working = hrrp.iloc[indices].copy()
    print(f"\n处理 {desc}: {len(hrrp_working)} samples")

    # 需要知道 manifest 中的样本序号对应 peak cache 的哪个索引
    # HRRP manifest 是按 sample_id 排序的，不是按 raw file 顺序
    # 需要建立 manifest sample_id → manifest row index 的映射
    # 但 peak cache 是按原始 metadata order 的（即 metadata.csv 的顺序）
    # metadata.csv 中每个样本有 unique 的 label, class_name, theta, phi, filename
    # 所以需要通过在 manifest 中查找对应的文件路径来匹配

    # 更简单的方法：manifest 是按 (modality, class_id, theta, phi_int, phi_raw)
    # 排序的，而 peak cache 是 metadata.csv 顺序。
    # metadata.csv 的顺序 = 类别×theta×phi 按某种顺序。
    # 我们需要一个映射：sample_id → cache_index

    # 方案：用 metadata.csv 的行号作为 cache index
    # manifest 中已有 filepath，可以反向查 metadata.csv
    # 或者直接在 manifest 中加一个 cache_idx 字段

    # 先构建映射: filename → cache_index
    print("\n构建 cache 索引映射...")
    import pandas as _pd
    meta = _pd.read_csv(os.path.join(PROJ, "data", "processed", "metadata.csv"))
    # meta['filename'] 是 "EA-18G_hrrp_theta_102_phi_0.05.mat"
    # 用这个作为 key
    filename_to_cache_idx = {row["filename"]: i for i, row in meta.iterrows()}
    # 构建 filepath → cache_idx
    # manifest 中 filepath 是完整路径，需要提取 filename

    print(f"  metadata rows: {len(meta)}")

    invalid_records = []
    graph_rows = []

    print(f"\n开始构建图...")
    for idx, (_, row) in enumerate(hrrp_working.iterrows()):
        if idx > 0 and idx % 5000 == 0:
            print(f"  ... {idx}/{len(hrrp_working)}")

        fname = os.path.basename(row["filepath"])
        cache_idx = filename_to_cache_idx.get(fname)

        if cache_idx is None:
            invalid_records.append({
                "sample_id": row["sample_id"],
                "error": "cache_idx not found",
                "filepath": row["filepath"],
            })
            continue

        # 读取 peak cache
        p = peak_tokens[cache_idx].copy()
        m = peak_mask[cache_idx].copy()

        data, ok, err = build_one_graph(p, m, row)
        if not ok:
            invalid_records.append({
                "sample_id": row["sample_id"],
                "error": err,
                "filepath": row["filepath"],
                "cache_idx": cache_idx,
            })
            graph_rows.append({
                "sample_id": row["sample_id"],
                "graph_path": "",
                "graph_valid": False,
                "num_nodes": 0,
                "num_edges": 0,
                "num_valid_peaks": 0,
                "has_nan_node": False,
                "has_nan_edge": False,
                "error": err,
                "class_name": row["class_name"],
                "class_split": row["class_split"],
                "phi_split": row["phi_split"],
                "hard_split": row["hard_split"],
                "theta": row["theta"],
                "phi": row["phi_int"],
                "phi_raw": row["phi_raw"],
                "modality": "HRRP",
            })
            continue

        filename = os.path.join(GRAPH_OUT_DIR, f"{row['sample_id']}.pt")
        if args.skip_exists and os.path.exists(filename):
            graph_rows.append({
                "sample_id": row["sample_id"],
                "graph_path": filename,
                "graph_valid": True,
                "num_nodes": data.x.shape[0],
                "num_edges": data.edge_index.shape[1],
                "num_valid_peaks": data.num_valid_peaks,
                "has_nan_node": False,
                "has_nan_edge": False,
                "error": "",
                "class_name": row["class_name"],
                "class_split": row["class_split"],
                "phi_split": row["phi_split"],
                "hard_split": row["hard_split"],
                "theta": row["theta"],
                "phi": row["phi_int"],
                "phi_raw": row["phi_raw"],
                "modality": "HRRP",
            })
            continue

        torch.save(data, filename)

        graph_rows.append({
            "sample_id": row["sample_id"],
            "graph_path": filename,
            "graph_valid": True,
            "num_nodes": data.x.shape[0],
            "num_edges": data.edge_index.shape[1],
            "num_valid_peaks": data.num_valid_peaks,
            "has_nan_node": False,
            "has_nan_edge": False,
            "error": "",
            "class_name": row["class_name"],
            "class_split": row["class_split"],
            "phi_split": row["phi_split"],
            "hard_split": row["hard_split"],
            "theta": row["theta"],
            "phi": row["phi_int"],
            "phi_raw": row["phi_raw"],
            "modality": "HRRP",
        })

    print(f"\n  成功: {len([r for r in graph_rows if r['graph_valid']])}")
    print(f"  失败: {len(invalid_records)}")

    # 保存索引
    index_df = pd.DataFrame(graph_rows)
    index_df.to_parquet(INDEX_PATH, index=False)
    print(f"  索引已保存: {INDEX_PATH}")

    # 计算归一化（使用 train split 的 graph）
    print("\n计算归一化统计量 (train split only)...")
    norm_stats = compute_normalizers(index_df, GRAPH_OUT_DIR, mode=desc)

    # 应用归一化到所有图
    print("应用归一化...")
    for _, row in index_df[index_df["graph_valid"]].iterrows():
        path = row["graph_path"]
        if not os.path.exists(path):
            continue
        data = torch.load(path, weights_only=False)
        data = apply_normalization(data, norm_stats)
        torch.save(data, path)

    with open(NORMALIZER_PATH, "w") as f:
        json.dump(norm_stats, f, indent=2)
    print(f"  归一化参数: {NORMALIZER_PATH}")

    # 生成报告
    report = generate_report(index_df, invalid_records, norm_stats)
    with open(REPORT_PATH, "w") as f:
        f.write(report)
    print(f"  报告: {REPORT_PATH}")

    # 保存无效图列表
    if invalid_records:
        pd.DataFrame(invalid_records).to_csv(INVALID_PATH, index=False)
        print(f"  无效图: {INVALID_PATH}")

    # 保存 debug 样本
    if args.debug:
        debug_rows = index_df[index_df["graph_valid"]].head(30).copy()
        # 附加 graph stats
        stats = []
        for _, dr in debug_rows.iterrows():
            path = dr["graph_path"]
            if os.path.exists(path):
                data = torch.load(path, weights_only=False)
                stats.append({
                    "sample_id": dr["sample_id"],
                    "nodes": data.x.shape[0],
                    "edges": data.edge_index.shape[1],
                    "edge_types": ",".join(
                        str(t) for t in data.edge_type.numpy().tolist()[:20]
                    ),
                    "first_node_x": data.x[0].numpy().tolist(),
                    "global_node_x": data.x[-1].numpy().tolist(),
                })
        pd.DataFrame(stats).to_csv(DEBUG_SAMPLES, index=False)
        print(f"  Debug 样本: {DEBUG_SAMPLES}")

    print(f"\nP1 {'debug' if args.debug else ''} 完成。")


if __name__ == "__main__":
    main()
