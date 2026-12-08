#!/usr/bin/env python3
"""轻量级 graph evaluation 脚本：在 image baseline 的共享 episode 上评估 Graph ProtoNet 和 RAGA-PB-SAPF。

不训练、不重采样、不重建图。只加载已有 checkpoint 和 graph 文件，做 inference-time evaluation。

Usage:
    python scripts/image_baselines/eval_graph_on_image_episodes.py \
        --episodes outputs/raga_image_baselines_v1/episodes/episodes_r5pct_s1_seed0.parquet \
        --graph_index data/processed/raga/graphs/isar_graph_index.parquet \
        --run_dir outputs/raga_pb/runs/r5pct_s1_seed0_p4_gpu0 \
        --hspb_path reports/raga/experiments/stage3/hspb_pb.pt \
        --ratio 5pct --shot 1 --seed 0 \
        --methods GraphProtoNet-GINE RAGAPB-SAPF \
        --device cuda:0
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader as PygLoader

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.raga.gine_encoder import GINEEncoder

CLASS_NAMES = ["EP-3E", "F18", "F22", "F35", "IDF", "QQY"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASS_NAMES)}


def l2n(x, dim=-1):
    return F.normalize(x, p=2, dim=dim)


def load_graph(path, device="cpu"):
    """加载单个 ISAR graph .pt 文件，确保必要的 batch 字段存在。"""
    g = torch.load(path, map_location=device, weights_only=False)
    # 单个 Data 对象需要 batch 字段供 GINEEncoder 使用
    if not hasattr(g, "batch") or g.batch is None:
        g.batch = torch.zeros(g.x.size(0), dtype=torch.long, device=device)
    return g


@torch.no_grad()
def build_embedding_cache(sample_ids, graph_paths, encoder, device, batch_size=64):
    """为一批 graph 文件提取 GINE embedding 缓存。"""
    graphs = []
    for gp in graph_paths:
        graphs.append(load_graph(gp, device))

    loader = PygLoader(graphs, batch_size=batch_size, shuffle=False)
    encoder.eval()
    all_z = []
    for batch in loader:
        batch = batch.to(device)
        z, _ = encoder(batch)
        z = l2n(z, dim=-1)
        all_z.append(z.cpu())

    all_z = torch.cat(all_z, dim=0)
    emb_cache = {}
    for sid, z_i in zip(sample_ids, all_z):
        emb_cache[sid] = z_i
    return emb_cache


def make_prototype(emb_cache, sample_id_list, class_name_list, class_ids):
    """构建每个 episode class 的 support prototype（支持 multi-shot 均值）。"""
    prototypes = []
    for cid in class_ids:
        idx = [i for i, cn in enumerate(class_name_list) if cn == cid]
        if not idx:
            raise RuntimeError(f"No support sample for class {cid}")
        z = torch.stack([emb_cache[sample_id_list[i]] for i in idx])
        prototypes.append(z.mean(dim=0))
    return l2n(torch.stack(prototypes, dim=0), dim=-1)


def predict_graph_protonet(emb_cache, query_sample_ids, support_proto, class_ids):
    """Graph ProtoNet: cosine evaluator。"""
    q_embs = torch.stack([emb_cache[sid] for sid in query_sample_ids])
    scores = l2n(q_embs) @ support_proto.T  # [N_q, 5]
    pred_local = scores.argmax(dim=1).tolist()
    pred_global = [class_ids[i] for i in pred_local]
    return pred_global, scores


def predict_ragapb_sapf(emb_cache, query_sample_ids, support_proto, class_ids,
                         translated_prior, alpha):
    """RAGA-PB-SAPF: shot-adaptive prototype fusion。"""
    q_embs = torch.stack([emb_cache[sid] for sid in query_sample_ids])
    # translated_prior 按 class_ids 顺序排列
    p_h = l2n(translated_prior, dim=-1)
    p_fused = l2n((1.0 - alpha) * support_proto + alpha * p_h, dim=-1)
    scores = l2n(q_embs) @ p_fused.T
    pred_local = scores.argmax(dim=1).tolist()
    pred_global = [class_ids[i] for i in pred_local]
    return pred_global, scores


def load_lpt_weight(run_dir, device):
    """加载 LPT 权重矩阵 W (128×128)。"""
    run_dir = Path(run_dir)
    lpt_path = run_dir / "lpt.pt"
    if not lpt_path.exists():
        raise FileNotFoundError(f"LPT not found: {lpt_path}")

    lpt_state = torch.load(str(lpt_path), map_location=device, weights_only=False)

    # LPT 格式: OrderedDict with "W.weight" key, shape [128, 128]
    if isinstance(lpt_state, dict):
        if "W.weight" in lpt_state:
            w = lpt_state["W.weight"]  # [128, 128]
        elif "weight" in lpt_state:
            w = lpt_state["weight"]
        else:
            # take first tensor
            for v in lpt_state.values():
                if hasattr(v, "shape") and len(v.shape) == 2:
                    w = v
                    break
            else:
                raise RuntimeError(f"No 2D weight found in LPT: {list(lpt_state.keys())}")
    else:
        raise RuntimeError(f"Unexpected LPT format: {type(lpt_state)}")

    return w.to(device)


def load_hspb_prototypes(hspb_path, device):
    """加载 HSPB，返回 dict[class_name -> prototype tensor (128,)]。"""
    hspb = torch.load(str(hspb_path), map_location=device, weights_only=False)

    if isinstance(hspb, dict) and "prototypes" in hspb:
        proto_dict = hspb["prototypes"]
    elif isinstance(hspb, dict):
        # 可能也是 class_name -> tensor
        first_val = next(iter(hspb.values())) if hspb else None
        if hasattr(first_val, "shape") and len(first_val.shape) == 1:
            proto_dict = hspb
        else:
            raise RuntimeError(f"Cannot interpret HSPB format: keys={list(hspb.keys())[:5]}")
    else:
        raise RuntimeError(f"Unexpected HSPB format: {type(hspb)}")

    # 确保所有 prototype 是 float32 tensor on device
    out = {}
    for k, v in proto_dict.items():
        out[k] = v.float().to(device)
    return out


def load_translated_prior(run_dir, hspb_path, class_ids, device):
    """加载 HSPB + LPT，为给定 class_ids 计算 translated HRRP prior。

    class_ids 是类别名字符串列表，如 ["F18", "F22", "F35", "IDF", "QQY"]。
    """
    W = load_lpt_weight(run_dir, device)  # [128, 128]
    proto_dict = load_hspb_prototypes(hspb_path, device)  # {class_name: tensor[128]}

    translated = []
    for cid in class_ids:
        p_h = proto_dict[cid].view(1, -1)  # [1, 128]
        # LPT: T(p_H) = Normalize(W @ p_H)
        p_t = l2n(torch.mv(W, p_h.squeeze(0)), dim=-1)  # [128]
        translated.append(p_t)

    return torch.stack(translated, dim=0)  # [num_classes, 128]


def predict_label_shuffle(emb_cache, query_sample_ids, support_proto, class_ids,
                           translated_prior, alpha, rng=None):
    """Label-Shuffle SAPF: 随机打乱 HRRP prior 的类别对应，破坏 HS→ISAR 对应。"""
    if rng is None:
        rng = np.random.default_rng()
    q_embs = torch.stack([emb_cache[sid] for sid in query_sample_ids])
    p_h = l2n(translated_prior, dim=-1)
    # 随机 permutation 打乱 prior 顺序
    perm = rng.permutation(len(class_ids))
    p_h_shuffled = p_h[perm]
    p_fused = l2n((1.0 - alpha) * support_proto + alpha * p_h_shuffled, dim=-1)
    scores = l2n(q_embs) @ p_fused.T
    pred_local = scores.argmax(dim=1).tolist()
    pred_global = [class_ids[i] for i in pred_local]
    return pred_global, scores


def get_alpha(shot, alpha_max=0.30, tau=1.0):
    """Shot-adaptive alpha: α_K = α_max * τ / (K + τ)"""
    K = shot if isinstance(shot, int) else 1
    return alpha_max * tau / (K + tau)


def eval_episodes(ep_df, graph_index, run_dir, hspb_path, ratio, shot, seed,
                   methods, device):
    """主评估函数。"""
    run_dir = Path(run_dir)
    graph_index = graph_index.set_index("sample_id")

    # Step 1: 收集所有 unique sample_ids
    all_sample_ids = ep_df["sample_id"].unique().tolist()
    print(f"Total unique sample_ids in episodes: {len(all_sample_ids)}")

    # Step 2: 映射到 graph path
    graph_paths = []
    valid_sample_ids = []
    for sid in all_sample_ids:
        if sid in graph_index.index:
            gp = graph_index.loc[sid, "graph_path"]
            if isinstance(gp, pd.Series):
                gp = gp.iloc[0]
            graph_paths.append(str(gp))
            valid_sample_ids.append(sid)
        else:
            print(f"  WARNING: sample_id {sid} not in graph_index")

    if len(valid_sample_ids) != len(all_sample_ids):
        raise RuntimeError(
            f"Missing graph mapping: {len(all_sample_ids) - len(valid_sample_ids)} sample_ids"
        )

    # Step 3: 加载 encoder
    enc_path = run_dir / "enc_isar_best.pt"
    if not enc_path.exists():
        raise FileNotFoundError(f"Encoder not found: {enc_path}")

    encoder = GINEEncoder().to(device)
    encoder.load_state_dict(torch.load(str(enc_path), map_location=device, weights_only=True))
    encoder.eval()
    print(f"Loaded encoder from {enc_path}")

    # Step 4: 提取所有 graph embedding（一次前向传播）
    emb_cache = build_embedding_cache(valid_sample_ids, graph_paths, encoder, device)
    print(f"Extracted embeddings for {len(emb_cache)} graphs")

    # Step 5: 加载 HSPB + LPT（RAGA-PB-SAPF / LabelShuffle-SAPF 需要）
    translated_prior_cache = {}
    needs_prior = "RAGAPB-SAPF" in methods or "LabelShuffle-SAPF" in methods
    if needs_prior:
        alpha = get_alpha(shot)
        print(f"Alpha for {shot}-shot: {alpha}")

    # Step 6: 逐 episode 评估
    episodes = sorted(ep_df["episode_id"].unique())
    all_rows = []

    for ep_id in episodes:
        ep = ep_df[ep_df["episode_id"] == ep_id]
        support = ep[ep["role"] == "support"]
        query = ep[ep["role"] == "query"]

        support_sids = support["sample_id"].tolist()
        support_cls = support["class_name"].tolist()
        query_sids = query["sample_id"].tolist()
        query_true = query["class_name"].tolist()

        class_ids = sorted(support["class_name"].unique().tolist())

        # Graph ProtoNet
        support_proto = make_prototype(emb_cache, support_sids, support_cls, class_ids)

        if "GraphProtoNet-GINE" in methods:
            preds_gpn, scores_gpn = predict_graph_protonet(
                emb_cache, query_sids, support_proto, class_ids
            )
            for i, sid in enumerate(query_sids):
                pred_local = int(scores_gpn[i].argmax().item())
                true_local = class_ids.index(query_true[i])
                other_max = max(float(scores_gpn[i][j]) for j in range(len(class_ids)) if j != pred_local)
                all_rows.append({
                    "method": "GraphProtoNet-GINE",
                    "group": "Graph",
                    "ratio": ratio,
                    "shot": shot,
                    "seed": seed,
                    "episode_id": ep_id,
                    "query_id": i,
                    "sample_id": sid,
                    "graph_sample_id": sid,
                    "true_label": query_true[i],
                    "pred_label": preds_gpn[i],
                    "correct": 1 if preds_gpn[i] == query_true[i] else 0,
                    "score_true": float(scores_gpn[i][true_local]),
                    "score_pred": float(scores_gpn[i][pred_local]),
                    "margin": float(scores_gpn[i][pred_local]) - other_max,
                    "episode_alignment": "exact_sample_id",
                    "evaluator": "cosine",
                })

        # RAGA-PB-SAPF
        if "RAGAPB-SAPF" in methods:
            # Cache translated prior per (class_ids tuple)
            cid_key = tuple(class_ids)
            if cid_key not in translated_prior_cache:
                translated_prior_cache[cid_key] = load_translated_prior(
                    run_dir, hspb_path, class_ids, device
                ).cpu()
            t_prior = translated_prior_cache[cid_key]
            alpha = get_alpha(shot)

            preds_sapf, scores_sapf = predict_ragapb_sapf(
                emb_cache, query_sids, support_proto, class_ids, t_prior, alpha
            )
            for i, sid in enumerate(query_sids):
                pred_local_s = int(scores_sapf[i].argmax().item())
                true_local_s = class_ids.index(query_true[i])
                other_max_s = max(float(scores_sapf[i][j]) for j in range(len(class_ids)) if j != pred_local_s)
                all_rows.append({
                    "method": "RAGAPB-SAPF",
                    "group": "Graph+HRRP",
                    "ratio": ratio,
                    "shot": shot,
                    "seed": seed,
                    "episode_id": ep_id,
                    "query_id": i,
                    "sample_id": sid,
                    "graph_sample_id": sid,
                    "true_label": query_true[i],
                    "pred_label": preds_sapf[i],
                    "correct": 1 if preds_sapf[i] == query_true[i] else 0,
                    "score_true": float(scores_sapf[i][true_local_s]),
                    "score_pred": float(scores_sapf[i][pred_local_s]),
                    "margin": float(scores_sapf[i][pred_local_s]) - other_max_s,
                    "episode_alignment": "exact_sample_id",
                    "evaluator": "cosine",
                    "alpha": alpha,
                })

        # Shuffled-prior control reported in the main comparison
        if "LabelShuffle-SAPF" in methods:
            cid_key = tuple(class_ids)
            if cid_key not in translated_prior_cache:
                translated_prior_cache[cid_key] = load_translated_prior(
                    run_dir, hspb_path, class_ids, device
                ).cpu()
            t_prior = translated_prior_cache[cid_key]
            alpha = get_alpha(shot)
            # 用 episode_id + seed 作为 rng seed，保证可复现
            rng = np.random.default_rng(seed * 10000 + ep_id)

            preds_ls, scores_ls = predict_label_shuffle(
                emb_cache, query_sids, support_proto, class_ids, t_prior, alpha, rng
            )
            for i, sid in enumerate(query_sids):
                pred_local_l = int(scores_ls[i].argmax().item())
                true_local_l = class_ids.index(query_true[i])
                other_max_l = max(float(scores_ls[i][j]) for j in range(len(class_ids)) if j != pred_local_l)
                all_rows.append({
                    "method": "LabelShuffle-SAPF",
                    "group": "Graph+ShuffledPrior",
                    "ratio": ratio,
                    "shot": shot,
                    "seed": seed,
                    "episode_id": ep_id,
                    "query_id": i,
                    "sample_id": sid,
                    "graph_sample_id": sid,
                    "true_label": query_true[i],
                    "pred_label": preds_ls[i],
                    "correct": 1 if preds_ls[i] == query_true[i] else 0,
                    "score_true": float(scores_ls[i][true_local_l]),
                    "score_pred": float(scores_ls[i][pred_local_l]),
                    "margin": float(scores_ls[i][pred_local_l]) - other_max_l,
                    "episode_alignment": "exact_sample_id",
                    "evaluator": "cosine",
                    "alpha": alpha,
                })

    result = pd.DataFrame(all_rows)

    # 打印汇总
    for method_name in result["method"].unique():
        sub = result[result["method"] == method_name]
        acc = sub["correct"].mean() * 100
        print(f"{method_name}: {acc:.2f}% ({sub['correct'].sum()}/{len(sub)})")

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--graph_index", default="data/processed/raga/graphs/isar_graph_index.parquet")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--hspb_path", default="reports/raga/experiments/stage3/hspb_pb.pt")
    ap.add_argument("--ratio", required=True)
    ap.add_argument("--shot", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--methods", nargs="+", default=["GraphProtoNet-GINE", "RAGAPB-SAPF"])
    ap.add_argument("--out_dir", default="reports/raga_image_baselines_v1/raw")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ep_df = pd.read_parquet(args.episodes)
    print(f"Loaded episodes: {len(ep_df)} rows, {ep_df['episode_id'].nunique()} episodes")

    graph_index = pd.read_parquet(args.graph_index)
    # 只保留 ISAR 模态
    if "modality" in graph_index.columns:
        graph_index = graph_index[graph_index["modality"] == "ISAR"].copy()
    print(f"Graph index: {len(graph_index)} ISAR graphs")

    result = eval_episodes(
        ep_df, graph_index, args.run_dir, args.hspb_path,
        args.ratio, args.shot, args.seed, args.methods, device
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for method_name in result["method"].unique():
        sub = result[result["method"] == method_name]
        fname = f"pred_{method_name}_aligned_{args.ratio}_s{args.shot}_seed{args.seed}.csv"
        fname = fname.replace(" ", "_").replace("(", "").replace(")", "")
        out_path = out_dir / fname
        sub.to_csv(out_path, index=False)
        print(f"Saved {len(sub)} predictions to {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
