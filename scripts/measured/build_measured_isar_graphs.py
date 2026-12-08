#!/usr/bin/env python3
"""
从实测复杂 ISAR .mat 文件构建散射响应图 (.pt 文件)。

复用 sim ISAR 图形构造器的拓扑函数（detect_centers, tokens_from_comps,
build_graph），保持边类型/边特征与 sim-pretrained ISAR GINE encoder 完全兼容。

用法:
  # 试运行
  PYTHONPATH=. python scripts/measured/build_measured_isar_graphs.py \\
    --mat_manifest reports/measured/audit/measured_isar_mat_manifest.csv \\
    --dry_run --max_frames_per_class 3

  # 全量构建
  PYTHONPATH=. python scripts/measured/build_measured_isar_graphs.py \\
    --mat_manifest reports/measured/audit/measured_isar_mat_manifest.csv

Input:
  --mat_manifest: CSV 文件，包含 source_mat, selected_key, split, class_name 列
                  由 mat 审计脚本生成

Output:
  - .pt graph files in data/processed/measured/graphs/isar_complex_amp/
  - reports/measured/audit/measured_isar_graph_build_manifest.csv
  - reports/measured/audit/measured_isar_graph_tensor_stats.csv
"""

import argparse
import importlib.util
import logging
import math
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import scipy.io as sio
from tqdm import tqdm

# ========== 项目根路径 ==========

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJ not in sys.path:
    sys.path.insert(0, PROJ)

# ========== 类别映射 ==========

CLASS_TO_ID = {"cesna": 0, "d715": 1, "yak": 2}
ID_TO_CLASS = {v: k for k, v in CLASS_TO_ID.items()}

# ========== 日志 ==========

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("build_measured_isar_graphs")


# ===================================================================
# 导入 sim ISAR 图形构造器核心函数
# ===================================================================
# 优先通过 importlib 加载原版函数，保证拓扑构造逻辑与 sim 端完全一致。
# 如果 importlib 失败，则使用精确副本（标注了原始路径和行号）。

_SIM_ISAR_PATH = os.path.join(PROJ, "scripts", "graphs", "build_isar_graphs.py")

_detect_centers = None
_tokens_from_comps = None
_build_graph = None


def _load_sim_functions():
    """尝试通过 importlib 加载 sim ISAR 图形构造器的三个核心函数。"""
    global _detect_centers, _tokens_from_comps, _build_graph
    try:
        spec = importlib.util.spec_from_file_location(
            "build_isar_graphs", _SIM_ISAR_PATH
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _detect_centers = mod.detect_centers
        _tokens_from_comps = mod.tokens_from_comps
        _build_graph = mod.build_graph
        logger.info(
            "[importlib] 已从 %s 加载 detect_centers / tokens_from_comps / build_graph",
            _SIM_ISAR_PATH,
        )
        return True
    except Exception as e:
        logger.warning("[importlib] 加载失败 (%s)，将使用本地副本", e)
        return False


# ===================================================================
# 本地副本（当 importlib 不可用时的 fallback）
# 与 scripts/graphs/build_isar_graphs.py 完全一致
# ===================================================================


def _resolve_edge_type(old, new):
    """
    边类型优先级：self(0) > global(3) > span(2) > knn(1)
    来源: scripts/graphs/build_isar_graphs.py lines 180-182
    """
    prio = {0: 0, 3: 1, 2: 2, 1: 3}
    return old if prio.get(old, 9) <= prio.get(new, 9) else new


def _detect_centers_local(M, lam=3.0, min_area=3, max_k=60):
    """
    从预处理后的响应图检测散射中心连通分量。
    来源: scripts/graphs/build_isar_graphs.py lines 42-76
    """
    from scipy import ndimage

    mad = np.median(np.abs(M - np.median(M))) + 1e-8
    th = np.median(M) + lam * mad
    bw = M > th
    bw = ndimage.binary_opening(bw, np.ones((2, 2)))
    bw = ndimage.binary_closing(bw, np.ones((2, 2)))
    lab, n = ndimage.label(bw)
    if n == 0:
        return [], False
    comps = []
    for lbl in range(1, n + 1):
        m = lab == lbl
        if m.sum() < min_area:
            continue
        ys, xs = np.where(m)
        vals = M[m]
        te = vals.sum()
        cx = (xs * vals).sum() / (te + 1e-8)
        cy = (ys * vals).sum() / (te + 1e-8)
        comps.append(
            {"area": int(m.sum()), "cx": cx, "cy": cy, "peak": vals.max(), "energy": te}
        )
    comps.sort(key=lambda c: c["energy"], reverse=True)
    comps = comps[:max_k]
    fallback = len(comps) == 0
    if fallback:
        H, W = M.shape
        flat = M.ravel()
        top = np.argpartition(flat, -10)[-10:]
        for idx in top:
            y, x = divmod(int(idx), W)
            comps.append(
                {"area": 1, "cx": x, "cy": y, "peak": flat[idx], "energy": flat[idx]}
            )
        comps.sort(key=lambda c: c["energy"], reverse=True)
        comps = comps[:max_k]
    return comps, fallback


def _tokens_from_comps_local(comps, M, shape, fallback):
    """
    将连通分量转换为 7D token。
    来源: scripts/graphs/build_isar_graphs.py lines 79-98
    """
    H, W = shape
    total_e = M.sum() + 1e-8
    tokens = []
    for c in comps:
        x = c["cx"] / (W - 1) * 2 - 1
        y = c["cy"] / (H - 1) * 2 - 1
        amp = np.log1p(c["energy"])
        scale = np.sqrt(c["area"] / np.pi)
        er = c["energy"] / total_e
        lc = c["peak"] - np.median(M)
        tokens.append([x, y, amp, scale, er, lc, 0.0])
    if not tokens:
        return np.zeros((0, 7), dtype=np.float32)
    t = np.array(tokens, dtype=np.float32)
    order = np.argsort(t[:, 2])[::-1]
    for i, idx in enumerate(order):
        t[idx, 6] = 1.0 - i / max(len(t) - 1, 1)
    return t


def _build_graph_local(tokens, meta, fallback):
    """
    从 token 构建 PyG Data 对象（KNN + spanning tree + global edges）。
    来源: scripts/graphs/build_isar_graphs.py lines 101-177
    注意: 原版在函数体内 import torch 和 torch_geometric。
    """
    from scipy.spatial.distance import pdist, squareform

    N = len(tokens)
    if N == 0:
        return None, "no centers", False
    gn = tokens.mean(axis=0, keepdims=True)
    x = np.concatenate([tokens, gn], axis=0)
    gid = N
    edges = {}
    for i in range(N + 1):
        edges[(i, i)] = 0
    k = min(6, N - 1) if N > 1 else 0
    if N > 1:
        coords = x[:N, :2]
        for i in range(N):
            d = np.sum((coords - coords[i]) ** 2, axis=1)
            d[i] = np.inf
            for j in np.argpartition(d, k)[:k]:
                u, v = i, int(j)
                edges[(u, v)] = _resolve_edge_type(edges.get((u, v)), 1)
    if N > 2:
        coords = x[:N, :2]
        dm = squareform(pdist(coords))
        in_tree = {0}
        while len(in_tree) < N:
            best = (np.inf, -1, -1)
            for u in in_tree:
                for v in range(N):
                    if v not in in_tree and dm[u, v] < best[0]:
                        best = (dm[u, v], u, v)
            in_tree.add(best[1])
            in_tree.add(best[2])
            edges[(best[1], best[2])] = _resolve_edge_type(
                edges.get((best[1], best[2])), 2
            )
            edges[(best[2], best[1])] = _resolve_edge_type(
                edges.get((best[2], best[1])), 2
            )
    for i in range(N):
        edges[(gid, i)] = _resolve_edge_type(edges.get((gid, i)), 3)
        edges[(i, gid)] = _resolve_edge_type(edges.get((i, gid)), 3)

    el = sorted(edges.keys())
    ei = np.array([[u for u, _ in el], [v for _, v in el]], dtype=np.int64)
    et = np.array([edges[k] for k in el], dtype=np.int64)
    ea = np.zeros((len(el), 8), dtype=np.float32)
    for ei_, (u, v) in enumerate(el):
        xu, xv = x[u], x[v]
        dx, dy = float(xv[0] - xu[0]), float(xv[1] - xu[1])
        dist = math.sqrt(dx ** 2 + dy ** 2)
        ea[ei_, 0] = dx
        ea[ei_, 1] = dy
        ea[ei_, 2] = dist
        ea[ei_, 3] = math.exp(-dist / 0.1)
        ea[ei_, 4] = float(xv[2] - xu[2])
        ea[ei_, 5] = math.log(
            max(abs(xv[2]), 1e-8) / max(abs(xu[2]), 1e-8)
        )
        ea[ei_, 6] = float(xv[3] - xu[3])
        ea[ei_, 7] = float(et[ei_])

    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(ea)):
        return None, "NaN/Inf", False
    if ei.max() >= N + 1:
        return None, "edge OOB", False

    import torch
    from torch_geometric.data import Data

    d = Data(
        x=torch.from_numpy(x).float(),
        edge_index=torch.from_numpy(ei).long(),
        edge_attr=torch.from_numpy(ea).float(),
        edge_type=torch.from_numpy(et).long(),
        y=torch.tensor(int(meta["class_id"]), dtype=torch.long),
        sample_id=str(meta["sample_id"]),
        class_id=int(meta["class_id"]),
        class_name=str(meta["class_name"]),
        theta=int(meta["theta"]),
        phi=int(meta["phi_int"]),
        class_split=str(meta["class_split"]),
        phi_split=str(meta["phi_split"]),
        hard_split=str(meta["hard_split"]),
        modality="ISAR",
        num_valid_centers=N,
        global_node_idx=gid,
        fallback_used=fallback,
    )
    return d, "ok", fallback


# ========== 派发：优先 importlib 版本，否则用本地副本 ==========

_loaded_sim = _load_sim_functions()

if _loaded_sim:
    detect_centers = _detect_centers
    tokens_from_comps = _tokens_from_comps
    build_graph = _build_graph
else:
    detect_centers = _detect_centers_local
    tokens_from_comps = _tokens_from_comps_local
    build_graph = _build_graph_local
    logger.info("[graph] 使用本地副本 detect_centers / tokens_from_comps / build_graph")


# ===================================================================
# 处理单个 .mat 文件
# ===================================================================


def process_one_mat(
    source_mat,
    selected_key,
    class_name,
    split,
    sample_id,
    out_dir,
    schema_version,
    lam,
    min_area,
    top_k,
    fallback_lam,
):
    """
    处理单个 .mat 文件，返回:
      (manifest_row, tensor_stats_row, graph_path_or_None, data_or_None)
    """
    manifest_row = {
        "sample_id": sample_id,
        "graph_path": "",
        "graph_valid": False,
        "num_nodes": 0,
        "num_edges": 0,
        "num_components_kept": 0,
        "class_name": class_name,
        "split": split,
        "source_mat": source_mat,
        "selected_key": selected_key,
        "shape_h": 0,
        "shape_w": 0,
        "fallback_used": False,
        "status": "FAIL_UNKNOWN",
        "error": "",
    }

    tensor_stats_row = {
        "sample_id": sample_id,
        "class_name": class_name,
        "split": split,
        "num_nodes": 0,
        "num_edges": 0,
        "node_dim": 0,
        "edge_dim": 0,
        "x_min": np.nan,
        "x_max": np.nan,
        "x_mean": np.nan,
        "x_std": np.nan,
        "x_has_nan": True,
        "x_has_inf": True,
        "edge_attr_min": np.nan,
        "edge_attr_max": np.nan,
        "edge_attr_has_nan": True,
        "edge_attr_has_inf": True,
        "num_components_kept": 0,
        "fallback_used": False,
    }

    # --- 1. 加载 .mat ---
    if not os.path.isfile(source_mat):
        manifest_row["status"] = "FAIL_FILE_NOT_FOUND"
        manifest_row["error"] = f"file not found: {source_mat}"
        return manifest_row, tensor_stats_row, None, None

    try:
        md = sio.loadmat(source_mat)
    except Exception as e:
        manifest_row["status"] = "FAIL_LOAD_ERROR"
        manifest_row["error"] = f"load error: {e}"
        return manifest_row, tensor_stats_row, None, None

    if selected_key not in md:
        manifest_row["status"] = "FAIL_KEY_NOT_FOUND"
        manifest_row["error"] = (
            f"key '{selected_key}' not found in {source_mat}. "
            f"Available keys: {list(md.keys())}"
        )
        return manifest_row, tensor_stats_row, None, None

    arr = md[selected_key]

    # --- 2. 检查 NaN/Inf（记录后清理）---
    has_nan = bool(np.any(np.isnan(arr)))
    has_inf = bool(np.any(np.isinf(arr)))
    if has_nan or has_inf:
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    # --- 3. 响应图 ---
    try:
        M = np.log1p(np.abs(arr).astype(np.float64))
    except Exception as e:
        manifest_row["status"] = "FAIL_RESPONSE_MAP"
        manifest_row["error"] = f"response map error: {e}"
        return manifest_row, tensor_stats_row, None, None

    H, W = M.shape
    manifest_row["shape_h"] = H
    manifest_row["shape_w"] = W

    # --- 4. 归一化（与 sim 一致）---
    med = np.median(M)
    mad = np.median(np.abs(M - med)) + 1e-12
    Z = (M - med) / mad

    # --- 5. 检测散射中心 ---
    comps, fallback_flag = detect_centers(Z, lam=lam, min_area=min_area, max_k=top_k)

    # 一级回退：空分量时用更宽松的阈值重试
    if len(comps) == 0 and fallback_lam != lam:
        comps2, _ = detect_centers(
            Z, lam=fallback_lam, min_area=min_area, max_k=top_k
        )
        if len(comps2) > 0:
            comps = comps2
            fallback_flag = True

    num_raw = len(comps)

    # --- 6. 仍为空: FAIL_EMPTY_GRAPH ---
    if len(comps) == 0:
        manifest_row["status"] = "FAIL_EMPTY_GRAPH"
        manifest_row["error"] = "no components after fallback"
        manifest_row["fallback_used"] = True
        tensor_stats_row["fallback_used"] = True
        return manifest_row, tensor_stats_row, None, None

    # --- 7. Token 构建 ---
    tokens = tokens_from_comps(comps, Z, Z.shape, fallback_flag)
    num_kept = tokens.shape[0]
    manifest_row["num_components_kept"] = num_kept
    manifest_row["fallback_used"] = fallback_flag
    tensor_stats_row["num_components_kept"] = num_kept
    tensor_stats_row["fallback_used"] = fallback_flag

    if num_kept == 0:
        manifest_row["status"] = "FAIL_EMPTY_GRAPH"
        manifest_row["error"] = "zero tokens after tokens_from_comps"
        return manifest_row, tensor_stats_row, None, None

    # --- 8. 构建 meta dict ---
    mat_basename = os.path.splitext(os.path.basename(source_mat))[0]
    meta = {
        "sample_id": sample_id,
        "class_id": CLASS_TO_ID[class_name],
        "class_name": class_name,
        "theta": 0,  # measured data 无姿态真值，占位
        "phi_int": 0,
        "class_split": "seen",
        "phi_split": split,
        "hard_split": split,
    }

    # --- 9. 调用 build_graph ---
    g, status, fb_flag = build_graph(tokens, meta, fallback_flag)

    if g is None:
        manifest_row["status"] = f"FAIL_BUILD_{status.upper().replace(' ', '_')}"
        manifest_row["error"] = status
        return manifest_row, tensor_stats_row, None, None

    # --- 10. 添加实测特定元数据 ---
    g.schema_version = schema_version
    g.response_map_type = "log1p_abs_complex"
    g.source_mat = source_mat
    g.selected_key = selected_key
    g.split = split
    g.class_name = class_name
    g.num_components_raw = num_raw
    g.num_components_kept = num_kept
    g.is_measured = True

    # --- 11. 保存 ---
    graph_path = os.path.join(out_dir, f"{sample_id}.pt")
    import torch

    torch.save(g, graph_path)

    # --- 12. 填充记录 ---
    manifest_row["graph_path"] = graph_path
    manifest_row["graph_valid"] = True
    manifest_row["num_nodes"] = g.x.shape[0]
    manifest_row["num_edges"] = g.edge_index.shape[1]
    manifest_row["status"] = "OK"
    manifest_row["error"] = ""

    x_np = g.x.numpy()
    ea_np = g.edge_attr.numpy()
    tensor_stats_row.update(
        {
            "num_nodes": g.x.shape[0],
            "num_edges": g.edge_index.shape[1],
            "node_dim": g.x.shape[1],
            "edge_dim": g.edge_attr.shape[1],
            "x_min": float(x_np.min()),
            "x_max": float(x_np.max()),
            "x_mean": float(x_np.mean()),
            "x_std": float(x_np.std()),
            "x_has_nan": bool(np.any(np.isnan(x_np))),
            "x_has_inf": bool(np.any(np.isinf(x_np))),
            "edge_attr_min": float(ea_np.min()),
            "edge_attr_max": float(ea_np.max()),
            "edge_attr_has_nan": bool(np.any(np.isnan(ea_np))),
            "edge_attr_has_inf": bool(np.any(np.isinf(ea_np))),
        }
    )

    info_extra = {
        "has_nan_input": has_nan,
        "has_inf_input": has_inf,
        "num_components_raw": num_raw,
    }
    return manifest_row, tensor_stats_row, graph_path, info_extra


# ===================================================================
# 可视化（dry-run 时使用）
# ===================================================================


# ===================================================================
# 汇总统计
# ===================================================================


def print_summary(manifest_df, tensor_stats_df, dry_run):
    """打印汇总统计到 stdout。"""
    print("\n" + "=" * 70)
    print("构建汇总")
    print("=" * 70)

    total = len(manifest_df)
    valid = manifest_df[manifest_df["graph_valid"]]
    failed = manifest_df[~manifest_df["graph_valid"]]

    n_success = len(valid)
    n_fail = len(failed)
    n_fallback = int(valid["fallback_used"].sum()) if len(valid) > 0 else 0

    # 空图（含失败中的 FAIL_EMPTY_GRAPH）
    n_empty = int((manifest_df["status"] == "FAIL_EMPTY_GRAPH").sum())

    print(f"  模式: {'dry_run' if dry_run else 'full'}")
    print(f"  总文件数:           {total}")
    print(f"  成功:               {n_success}")
    print(f"  回退 (fallback):    {n_fallback}")
    print(f"  失败:               {n_fail}")
    print(f"  空图:               {n_empty}")

    # 每类 / 每 split 分布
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
              + ("[OK]" if node_dims.tolist() == [7] else "[MISMATCH! 应为 7]"))
        print(f"  edge_dim 分布: {edge_dims.tolist()} "
              + ("[OK]" if edge_dims.tolist() == [8] else "[MISMATCH! 应为 8]"))

        # 组件数量分布
        comps = valid_tensor["num_components_kept"]
        print(f"\n  num_components_kept: "
              f"min={int(comps.min())}, max={int(comps.max())}, "
              f"mean={comps.mean():.1f}, median={int(comps.median())}")

        # 图大小分布
        nodes = valid_tensor["num_nodes"]
        edges = valid_tensor["num_edges"]
        print(f"  num_nodes:  min={int(nodes.min())}, max={int(nodes.max())}, "
              f"mean={nodes.mean():.1f}, median={int(nodes.median())}")
        print(f"  num_edges:  min={int(edges.min())}, max={int(edges.max())}, "
              f"mean={edges.mean():.1f}, median={int(edges.median())}")

        # NaN/Inf 检查
        nan_nodes = int(valid_tensor["x_has_nan"].sum())
        inf_nodes = int(valid_tensor["x_has_inf"].sum())
        nan_edges = int(valid_tensor["edge_attr_has_nan"].sum())
        inf_edges = int(valid_tensor["edge_attr_has_inf"].sum())
        print(f"\n  图内 NaN 检查:")
        print(f"    节点 x NaN: {nan_nodes}, Inf: {inf_nodes}")
        print(f"    边 attr NaN: {nan_edges}, Inf: {inf_edges}")

    # 失败原因分布
    if n_fail > 0:
        print(f"\n  失败原因分布:")
        for status, cnt in failed["status"].value_counts().items():
            print(f"    {status}: {cnt}")

    # 输入 NaN/Inf 统计
    nan_input = manifest_df["error"].str.contains("NaN", na=False).sum()
    inf_input = manifest_df["error"].str.contains("Inf", na=False).sum()
    if nan_input > 0:
        print(f"\n  输入 NaN 条数: {nan_input}")
    if inf_input > 0:
        print(f"  输入 Inf 条数: {inf_input}")

    print("")


# ===================================================================
# main
# ===================================================================


def main():
    parser = argparse.ArgumentParser(
        description="从实测复杂 ISAR .mat 文件构建散射响应图"
    )
    parser.add_argument(
        "--mat_manifest",
        type=str,
        required=True,
        help="measured_isar_mat_manifest.csv 路径（mat 审计输出）",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=os.path.join(PROJ, "data", "processed", "measured", "graphs",
                             "isar_complex_amp"),
        help="输出 .pt 文件目录",
    )
    parser.add_argument(
        "--report_dir",
        type=str,
        default=os.path.join(PROJ, "reports", "measured", "audit"),
        help="审计报告输出目录",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="试运行模式：每个类别只处理 max_frames_per_class 帧",
    )
    parser.add_argument(
        "--max_frames_per_class",
        type=int,
        default=3,
        help="dry_run 时每类最多处理帧数",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=60,
        help="最多保留的散射中心数量",
    )
    parser.add_argument(
        "--lam",
        type=float,
        default=3.0,
        help="检测阈值系数: threshold = median + lam * MAD",
    )
    parser.add_argument(
        "--min_area",
        type=int,
        default=3,
        help="连通分量的最小像素面积",
    )
    parser.add_argument(
        "--fallback_lam",
        type=float,
        default=2.0,
        help="空图时的回退阈值系数",
    )
    parser.add_argument(
        "--schema_version",
        type=str,
        default="sim_isar_graph_v1_complex_amp",
        help="图 schema 版本标识",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("实测 ISAR 散射响应图构建器")
    print("=" * 70)
    print(f"  mat_manifest:  {args.mat_manifest}")
    print(f"  out_dir:       {args.out_dir}")
    print(f"  report_dir:    {args.report_dir}")
    print(f"  dry_run:       {args.dry_run}")
    print(f"  top_k:         {args.top_k}")
    print(f"  lam:           {args.lam}")
    print(f"  min_area:      {args.min_area}")
    print(f"  fallback_lam:  {args.fallback_lam}")
    print(f"  schema_version:{args.schema_version}")
    print(f"  sim ISAR 源:   {_SIM_ISAR_PATH}")
    print(f"  使用 sim 函数:  {'importlib' if _loaded_sim else 'local copy'}")
    print()

    # -------- 加载 manifest --------
    if not os.path.isfile(args.mat_manifest):
        logger.error("mat_manifest 不存在: %s", args.mat_manifest)
        sys.exit(1)

    mani = pd.read_csv(args.mat_manifest)
    logger.info("加载 manifest: %d 行, columns=%s", len(mani), mani.columns.tolist())

    # 校验必需列
    required_cols = {"source_mat", "selected_key", "split", "class_name"}
    missing = required_cols - set(mani.columns)
    if missing:
        logger.error("Manifest 缺少必需列: %s", missing)
        sys.exit(1)

    # 只处理 status==OK 的记录（如果存在 status 列）
    if "status" in mani.columns:
        n_before = len(mani)
        mani = mani[mani["status"] == "OK"].copy()
        logger.info(
            "过滤 status==OK: %d -> %d (排除 %d 条非 OK)",
            n_before,
            len(mani),
            n_before - len(mani),
        )

    # 校验 class_name 合法
    known_classes = set(CLASS_TO_ID.keys())
    unknown = set(mani["class_name"].unique()) - known_classes
    if unknown:
        logger.warning("Manifest 中有未知类别: %s (已知: %s)", unknown, known_classes)

    # -------- dry-run 裁剪 --------
    if args.dry_run:
        subsets = []
        for cls_name in sorted(known_classes):
            cls_df = mani[mani["class_name"] == cls_name]
            subsets.append(cls_df.head(args.max_frames_per_class))
        mani = pd.concat(subsets, ignore_index=True)
        logger.info(
            "dry_run: 每个类别最多 %d 帧, 总计 %d 帧",
            args.max_frames_per_class,
            len(mani),
        )

    # -------- 准备输出目录 --------
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)

    # -------- 构建图 --------
    manifest_rows = []
    tensor_stats_rows = []

    logger.info("开始处理 %d 个 .mat 文件...", len(mani))

    for idx, (_, row) in enumerate(
        tqdm(mani.iterrows(), total=len(mani), desc="building ISAR graphs")
    ):
        source_mat = row["source_mat"]
        selected_key = row["selected_key"]
        class_name = str(row["class_name"]).lower()
        split = str(row["split"])

        # 规范化 class_name（支持大写/Cesna 等变体)
        if class_name not in CLASS_TO_ID:
            # 尝试匹配
            for key in CLASS_TO_ID:
                if key in class_name:
                    class_name = key
                    break
            else:
                logger.warning(
                    "未知类别 %s (文件: %s)，跳过", class_name, source_mat
                )
                manifest_rows.append(
                    {
                        "sample_id": f"UNKNOWN_{idx}",
                        "graph_path": "",
                        "graph_valid": False,
                        "num_nodes": 0,
                        "num_edges": 0,
                        "num_components_kept": 0,
                        "class_name": class_name,
                        "split": split,
                        "source_mat": source_mat,
                        "selected_key": selected_key,
                        "shape_h": 0,
                        "shape_w": 0,
                        "fallback_used": False,
                        "status": "FAIL_UNKNOWN_CLASS",
                        "error": f"unknown class: {class_name}",
                    }
                )
                tensor_stats_rows.append(
                    {
                        "sample_id": f"UNKNOWN_{idx}",
                        "class_name": class_name,
                        "split": split,
                        "num_nodes": 0,
                        "num_edges": 0,
                        "node_dim": 0,
                        "edge_dim": 0,
                        "x_min": np.nan,
                        "x_max": np.nan,
                        "x_mean": np.nan,
                        "x_std": np.nan,
                        "x_has_nan": True,
                        "x_has_inf": True,
                        "edge_attr_min": np.nan,
                        "edge_attr_max": np.nan,
                        "edge_attr_has_nan": True,
                        "edge_attr_has_inf": True,
                        "num_components_kept": 0,
                        "fallback_used": False,
                    }
                )
                continue

        # 生成 sample_id
        mat_basename = os.path.splitext(os.path.basename(source_mat))[0]
        sample_id = f"isar_complex_amp__{class_name}__{mat_basename}"

        m_row, ts_row, gpath, extra = process_one_mat(
            source_mat=source_mat,
            selected_key=selected_key,
            class_name=class_name,
            split=split,
            sample_id=sample_id,
            out_dir=args.out_dir,
            schema_version=args.schema_version,
            lam=args.lam,
            min_area=args.min_area,
            top_k=args.top_k,
            fallback_lam=args.fallback_lam,
        )

        manifest_rows.append(m_row)
        tensor_stats_rows.append(ts_row)

    # -------- 保存输出 --------
    manifest_df = pd.DataFrame(manifest_rows)
    stats_df = pd.DataFrame(tensor_stats_rows)

    manifest_path = os.path.join(
        args.report_dir, "measured_isar_graph_build_manifest.csv"
    )
    manifest_df.to_csv(manifest_path, index=False)
    logger.info("Manifest 已保存: %s (%d 行)", manifest_path, len(manifest_df))

    stats_path = os.path.join(
        args.report_dir, "measured_isar_graph_tensor_stats.csv"
    )
    stats_df.to_csv(stats_path, index=False)
    logger.info("Tensor stats 已保存: %s (%d 行)", stats_path, len(stats_df))

    # -------- 打印汇总 --------
    print_summary(manifest_df, stats_df, args.dry_run)

    print("完毕。")


if __name__ == "__main__":
    t0 = time.time()
    main()
    logger.info("总耗时: %.0f 秒", time.time() - t0)
