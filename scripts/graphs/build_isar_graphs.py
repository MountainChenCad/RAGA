#!/usr/bin/env python3
"""
ISAR scattering-response graph builder with normalization and resume support.

用法:
  python3 scripts/graphs/build_isar_graphs.py --stratified
  python3 scripts/graphs/build_isar_graphs.py --full
  python3 scripts/graphs/build_isar_graphs.py --full --resume
"""

import argparse, os, sys, json, math, time
from collections import Counter
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial.distance import pdist, squareform
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST = os.path.join(PROJ, "data", "processed", "raga", "unified_manifest.parquet")
ISAR_DIR = os.path.join(PROJ, "data", "simulated", "isar")
GRAPH_OUT = os.path.join(PROJ, "data", "processed", "raga", "graphs", "isar")
NORM_PATH = os.path.join(PROJ, "data", "processed", "raga", "normalizers", "isar_graph_normalizer.json")
REPORT = os.path.join(PROJ, "reports", "raga")
IDX_PATH = os.path.join(PROJ, "data", "processed", "raga", "graphs", "isar_graph_index.parquet")

os.makedirs(GRAPH_OUT, exist_ok=True)
os.makedirs(os.path.join(PROJ, "data", "processed", "raga", "normalizers"), exist_ok=True)

# ============================================================

def rgb_to_logamp(filepath):
    img = Image.open(filepath).convert("L")
    arr = np.array(img, dtype=np.float32) / 255.0
    M = np.log1p(arr * 10)
    med, mad = np.median(M), np.median(np.abs(M - np.median(M))) + 1e-8
    return (M - med) / mad, arr


def detect_centers(M, lam=3.0, min_area=3, max_k=60):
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
        comps.append({"area": int(m.sum()), "cx": cx, "cy": cy,
                       "peak": vals.max(), "energy": te})
    comps.sort(key=lambda c: c["energy"], reverse=True)
    comps = comps[:max_k]
    fallback = (len(comps) == 0)
    if fallback:
        H, W = M.shape
        flat = M.ravel()
        top = np.argpartition(flat, -10)[-10:]
        for idx in top:
            y, x = divmod(idx, W)
            comps.append({"area": 1, "cx": x, "cy": y,
                          "peak": flat[idx], "energy": flat[idx]})
        comps.sort(key=lambda c: c["energy"], reverse=True)
        comps = comps[:max_k]
    return comps, fallback


def tokens_from_comps(comps, M, shape, fallback):
    H, W = shape
    total_e = M.sum() + 1e-8
    tokens = []
    for c in comps:
        x = c["cx"] / (W - 1) * 2 - 1
        y = c["cy"] / (H - 1) * 2 - 1
        amp = np.log1p(c["energy"])
        scale = np.sqrt(c["area"] / np.pi)
        er = c["energy"] / total_e
        # local contrast: approx as (peak - global median)
        lc = c["peak"] - np.median(M)
        tokens.append([x, y, amp, scale, er, lc, 0.0])
    if not tokens:
        return np.zeros((0, 7), dtype=np.float32)
    t = np.array(tokens, dtype=np.float32)
    order = np.argsort(t[:, 2])[::-1]
    for i, idx in enumerate(order):
        t[idx, 6] = 1.0 - i / max(len(t) - 1, 1)
    return t


def build_graph(tokens, meta, fallback):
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
                edges[(u, v)] = _resolve(edges.get((u, v)), 1)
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
            edges[(best[1], best[2])] = _resolve(edges.get((best[1], best[2])), 2)
            edges[(best[2], best[1])] = _resolve(edges.get((best[2], best[1])), 2)
    for i in range(N):
        edges[(gid, i)] = _resolve(edges.get((gid, i)), 3)
        edges[(i, gid)] = _resolve(edges.get((i, gid)), 3)

    el = sorted(edges.keys())
    ei = np.array([[u for u, _ in el], [v for _, v in el]], dtype=np.int64)
    et = np.array([edges[k] for k in el], dtype=np.int64)
    ea = np.zeros((len(el), 8), dtype=np.float32)
    for ei_, (u, v) in enumerate(el):
        xu, xv = x[u], x[v]
        dx, dy = float(xv[0] - xu[0]), float(xv[1] - xu[1])
        dist = math.sqrt(dx**2 + dy**2)
        ea[ei_, 0] = dx
        ea[ei_, 1] = dy
        ea[ei_, 2] = dist
        ea[ei_, 3] = math.exp(-dist / 0.1)
        ea[ei_, 4] = float(xv[2] - xu[2])
        ea[ei_, 5] = math.log(max(abs(xv[2]), 1e-8) / max(abs(xu[2]), 1e-8))
        ea[ei_, 6] = float(xv[3] - xu[3])
        ea[ei_, 7] = float(et[ei_])

    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(ea)):
        return None, "NaN/Inf", False
    if ei.max() >= N + 1:
        return None, "edge OOB", False

    import torch
    from torch_geometric.data import Data
    d = Data(x=torch.from_numpy(x).float(),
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
             modality="ISAR", num_valid_centers=N,
             global_node_idx=gid, fallback_used=fallback)
    return d, "ok", fallback


def _resolve(old, new):
    prio = {0: 0, 3: 1, 2: 2, 1: 3}
    return old if prio.get(old, 9) <= prio.get(new, 9) else new


# ============================================================
# 归一化

def compute_norm(index_df):
    train = index_df[(index_df["graph_valid"]) & (index_df["hard_split"] == "train")]
    if len(train) == 0:
        print("  [WARN] No train graphs; using all valid for norm stats")
        train = index_df[index_df["graph_valid"]]
    if len(train) == 0:
        return {"tau": 0.1, "node_median": [0]*7, "node_mad": [1]*7,
                "edge_median": [0]*8, "edge_mad": [1]*8}
    import torch
    xs, es, drs = [], [], []
    for _, r in train.iterrows():
        p = r["graph_path"]
        if not os.path.exists(p): continue
        g = torch.load(p, weights_only=False)
        xs.append(g.x.numpy()[:g.num_valid_centers])
        es.append(g.edge_attr.numpy())
        drs.append(np.abs(g.edge_attr[:, 2].numpy()))
    all_x = np.concatenate(xs) if xs else np.zeros((1, 7))
    all_e = np.concatenate(es) if es else np.zeros((1, 8))
    all_d = np.concatenate(drs) if drs else np.array([0.1])
    tau = float(np.median(all_d[all_d > 0])) if len(all_d) > 0 else 0.1
    return {
        "tau": max(tau, 0.001),
        "node_median": all_x.mean(axis=0).tolist(),
        "node_mad": np.abs(all_x - all_x.mean(axis=0, keepdims=True)).mean(axis=0).tolist(),
        "edge_median": all_e.mean(axis=0).tolist(),
        "edge_mad": np.abs(all_e - all_e.mean(axis=0, keepdims=True)).mean(axis=0).tolist(),
        "n_train": int(len(train)),
    }


def apply_norm(index_df, norm):
    import torch
    xm = np.array(norm["node_median"]); xd = np.array(norm["node_mad"]) + 1e-8
    em = np.array(norm["edge_median"]); ed = np.array(norm["edge_mad"]) + 1e-8
    tau = norm["tau"]
    for _, r in index_df.iterrows():
        if not r["graph_valid"]: continue
        p = r["graph_path"]
        if not os.path.exists(p): continue
        g = torch.load(p, weights_only=False)
        xn = g.x.numpy()
        en = g.edge_attr.numpy()
        xn_n = (xn - xm) / xd
        en_n = en.copy()
        en_n[:, 0] = (en[:, 0] - em[0]) / ed[0]
        en_n[:, 1] = (en[:, 1] - em[1]) / ed[1]
        en_n[:, 2] = (en[:, 2] - em[2]) / ed[2]
        en_n[:, 3] = np.exp(-np.abs(en_n[:, 2]) / max(tau, 0.001))
        en_n[:, 4] = (en[:, 4] - em[4]) / ed[4]
        en_n[:, 5] = (en[:, 5] - em[5]) / ed[5]
        en_n[:, 6] = (en[:, 6] - em[6]) / ed[6]
        en_n[:, 7] = en[:, 7]
        if np.any(~np.isfinite(xn_n)): xn_n = np.nan_to_num(xn_n, 0)
        if np.any(~np.isfinite(en_n)): en_n = np.nan_to_num(en_n, 0)
        g.x = torch.from_numpy(xn_n.clip(-10, 10).astype(np.float32))
        g.edge_attr = torch.from_numpy(en_n.clip(-10, 10).astype(np.float32))
        torch.save(g, p)


# ============================================================
# main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stratified", action="store_true")
    p.add_argument("--full", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    if not (args.stratified or args.full):
        print("Use --stratified or --full")
        return

    mani = pd.read_parquet(MANIFEST)
    isar = mani[mani["modality"] == "ISAR"].copy()
    print(f"ISAR manifest: {len(isar)}")

    if args.stratified:
        samples = []
        for cls in sorted(isar["class_name"].unique()):
            cdf = isar[isar["class_name"] == cls]
            samples.append(cdf.head(50))
        isar = pd.concat(samples)
        print(f"Stratified: {len(isar)} ({len(samples)} classes × 50)")
    if args.limit > 0:
        isar = isar.head(args.limit)

    # resume
    done_ids = set()
    if args.resume and os.path.exists(IDX_PATH):
        old_idx = pd.read_parquet(IDX_PATH)
        done_ids = set(old_idx[old_idx["graph_valid"]]["sample_id"].tolist())
        print(f"  恢复: {len(done_ids)} graphs 已存在")

    index = []
    invalid = []

    for i, (_, row) in enumerate(isar.iterrows()):
        if i % 200 == 0:
            print(f"  {i}/{len(isar)}")

        sid = row["sample_id"]
        if sid in done_ids:
            old_row = old_idx[old_idx["sample_id"] == sid].iloc[0]
            index.append(old_row.to_dict())
            continue

        fp = row["filepath"]
        if not os.path.exists(fp):
            invalid.append({"sample_id": sid, "error": "file not found"})
            _add(index, sid, "", False, 0, 0, 0, row, "file not found", False)
            continue

        try:
            M, orig = rgb_to_logamp(fp)
        except Exception as e:
            invalid.append({"sample_id": sid, "error": f"load:{e}"})
            _add(index, sid, "", False, 0, 0, 0, row, f"load:{e}", False)
            continue

        comps, fb = detect_centers(M)
        tokens = tokens_from_comps(comps, M, orig.shape, fb)
        g, status, fb_flag = build_graph(tokens, row, fb)

        if g is None:
            invalid.append({"sample_id": sid, "error": status})
            _add(index, sid, "", False, 0, 0, len(tokens), row, status, fb)
            continue

        out = os.path.join(GRAPH_OUT, f"{sid}.pt")
        import torch
        torch.save(g, out)
        _add(index, sid, out, True, g.x.shape[0], g.edge_index.shape[1],
             g.num_valid_centers, row, "", fb_flag)

    idx = pd.DataFrame(index)
    idx.to_parquet(IDX_PATH, index=False)
    print(f"\n成功: {(idx['graph_valid']==True).sum()}, 失败: {(idx['graph_valid']==False).sum()}, fallback: {idx['fallback_used'].sum()}")

    # 归一化
    print("\n计算归一化...")
    norm = compute_norm(idx)
    with open(NORM_PATH, "w") as f:
        json.dump(norm, f, indent=2)
    print(f"  tau={norm['tau']:.4f}, n_train={norm.get('n_train', 0)}")

    print("应用归一化...")
    apply_norm(idx, norm)

    # 报告
    valid = idx[idx["graph_valid"]]
    rpt = f"""# ISAR Scattering Graph 报告

- Total: {len(isar)}
- Success: {len(valid)}
- Failed: {len(invalid)}
- Fallback: {valid['fallback_used'].sum()}

## 节点 (num_valid_centers)
- min={valid['num_valid_centers'].min()} max={valid['num_valid_centers'].max()}
- mean={valid['num_valid_centers'].mean():.1f} med={valid['num_valid_centers'].median():.0f}

## 边
- min={valid['num_edges'].min()} max={valid['num_edges'].max()}
- mean={valid['num_edges'].mean():.1f} med={valid['num_edges'].median():.0f}

## Split
"""
    for s in ["train", "val", "test", "unused"]:
        rpt += f"- {s}: {(valid['hard_split']==s).sum()}\n"
    rpt += f"\n## 归一化\ntau={norm['tau']:.4f}, n_train={norm.get('n_train','?')}\n"
    if invalid:
        rpt += f"\n## Invalid ({len(invalid)})\n"
        for r in invalid[:20]:
            rpt += f"- {r['sample_id']}: {r['error']}\n"
    with open(os.path.join(REPORT, "isar_graph_report.md"), "w") as f:
        f.write(rpt)
    if invalid:
        pd.DataFrame(invalid).to_csv(os.path.join(REPORT, "isar_invalid_graphs.csv"), index=False)

    print(f"Report: {REPORT}/isar_graph_report.md")
    print("ISAR graph construction complete.")


def _add(lst, sid, path, valid, nodes, edges, centers, meta, err, fb):
    lst.append({
        "sample_id": sid, "graph_path": path, "graph_valid": valid,
        "num_nodes": nodes, "num_edges": edges, "num_valid_centers": centers,
        "class_name": meta["class_name"], "class_split": meta["class_split"],
        "phi_split": meta["phi_split"], "hard_split": meta["hard_split"],
        "theta": meta["theta"], "phi": meta["phi_int"],
        "fallback_used": fb, "error": err, "modality": "ISAR",
    })


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"Total: {time.time()-t0:.0f}s")
