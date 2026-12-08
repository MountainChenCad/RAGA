#!/usr/bin/env python3
"""B2-A: RelationNet-R18-FrozenHead — frozen ResNet18 512-d feature + trainable relation head."""
import argparse
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import set_seed, l2n, CLASS_NAMES, CLASS_TO_ID, ID_TO_CLASS
from feature_store import FeatureStore


class RelationHead(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, q, p):
        n, d = q.shape
        c = p.shape[0]
        qx = q[:, None, :].expand(n, c, d)
        px = p[None, :, :].expand(n, c, d)
        feat = torch.cat([qx, px, torch.abs(qx - px), qx * px], dim=-1)
        return self.net(feat).squeeze(-1)


def make_protos(support_z, support_y, episode_classes):
    protos = []
    for c in episode_classes:
        protos.append(support_z[support_y == c].mean(0))
    return l2n(torch.stack(protos, 0))


def sample_training_episodes(support_pool_df, store, device, n_way, shot, q_per_class, n_episodes, seed):
    rng = random.Random(seed)
    classes = sorted(set(support_pool_df["class_name"]))
    # adapt q_per_class for small support pools
    n_per_cls = min(len(support_pool_df[support_pool_df["class_name"] == c]) for c in classes)
    q_train = max(2, min(q_per_class, n_per_cls - shot))
    print(f"  Training episodes: shot={shot}, q_per_class={q_train} (pool={n_per_cls}/class)")
    episodes = []

    for ep in range(n_episodes):
        ep_classes = rng.sample(classes, n_way)
        support_ids, query_ids = [], []
        support_y_list, query_y_list = [], []

        for local_id, cls in enumerate(ep_classes):
            sg = support_pool_df[support_pool_df["class_name"] == cls]
            if len(sg) < shot + q_train:
                continue
            sample = sg.sample(n=shot + q_train, replace=False,
                               random_state=rng.randint(0, 10**9))
            s_rows = sample.iloc[:shot]
            q_rows = sample.iloc[shot:shot + q_train]
            support_ids.extend(s_rows["sample_id"].tolist())
            query_ids.extend(q_rows["sample_id"].tolist())
            support_y_list.extend([CLASS_TO_ID[cls]] * shot)
            query_y_list.extend([CLASS_TO_ID[cls]] * q_train)

        if len(set(support_y_list)) < n_way:
            continue  # skip episode if not enough samples for all classes

        support_z = store.get(support_ids).to(device)
        query_z = store.get(query_ids).to(device)
        episodes.append({
            "support_z": support_z,
            "support_y": torch.tensor(support_y_list, dtype=torch.long, device=device),
            "query_z": query_z,
            "query_y": torch.tensor(query_y_list, dtype=torch.long, device=device),
            "episode_classes": [CLASS_TO_ID[c] for c in ep_classes],
        })
    return episodes


def get_episode_classes(support_df):
    tmp = support_df[["class_name", "class_id", "episode_class_id"]].drop_duplicates()
    tmp = tmp.sort_values("episode_class_id")
    return tmp["class_id"].astype(int).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--ratio", type=float, required=True)
    ap.add_argument("--ratio_name", required=True)
    ap.add_argument("--train_shot", type=int, required=True)
    ap.add_argument("--eval_shot", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--train_eps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--out_dir", default="reports/raga_image_baselines_v1/raw")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # load index, build train pool subset
    idx = pd.read_parquet(args.index)
    idx = idx[idx["class_name"].isin(CLASS_NAMES)]
    train_pool = idx[idx["split"] == "train"]
    rng = torch.Generator().manual_seed(args.seed)
    parts = []
    for cls in CLASS_NAMES:
        g = train_pool[train_pool["class_name"] == cls]
        k = max(1, int(round(len(g) * args.ratio)))
        idx_sel = torch.randperm(len(g), generator=rng)[:k].tolist()
        parts.append(g.iloc[idx_sel])
    train_subset = pd.concat(parts, ignore_index=True)

    store = FeatureStore(args.features, device=device)

    # generate training episodes
    train_eps = sample_training_episodes(
        train_subset, store, device,
        n_way=5, shot=args.train_shot, q_per_class=5,
        n_episodes=args.train_eps, seed=args.seed)
    print(f"Generated {len(train_eps)} training episodes (train_shot={args.train_shot})")

    # train relation head
    head = RelationHead(dim=512).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)

    for ep_idx, ep in enumerate(train_eps):
        protos = make_protos(ep["support_z"], ep["support_y"], ep["episode_classes"])
        scores = head(ep["query_z"], protos)
        local_y = torch.tensor(
            [ep["episode_classes"].index(int(y.item())) for y in ep["query_y"]],
            dtype=torch.long, device=device)
        loss = F.cross_entropy(scores, local_y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep_idx % 200 == 0:
            print(f"  ep {ep_idx}: loss={float(loss.item()):.4f}")

    head.eval()

    # evaluate on test episodes
    ep_df = pd.read_parquet(args.episodes)
    all_rows = []

    for ep_id, g in ep_df.groupby("episode_id"):
        support_df = g[g["role"] == "support"].sort_values(["episode_class_id", "shot_index"])
        query_df = g[g["role"] == "query"].sort_values(["episode_class_id", "shot_index"])

        support_ids = support_df["sample_id"].tolist()
        query_ids = query_df["sample_id"].tolist()

        support_z = store.get(support_ids).to(device)
        query_z = store.get(query_ids).to(device)
        support_y = torch.tensor(
            support_df["class_id"].astype(int).tolist(),
            dtype=torch.long, device=device)
        query_y = torch.tensor(
            query_df["class_id"].astype(int).tolist(),
            dtype=torch.long, device=device)

        episode_classes = get_episode_classes(support_df)
        protos = make_protos(support_z, support_y, episode_classes)

        with torch.no_grad():
            scores = head(query_z, protos)

        pred_local = scores.argmax(1)
        pred_global = torch.tensor(
            [episode_classes[i] for i in pred_local.tolist()],
            device=device, dtype=torch.long)

        for i in range(len(query_df)):
            true_g = int(query_y[i].item())
            pred_g = int(pred_global[i].item())
            pred_l = int(pred_local[i].item())

            s = scores[i]
            true_l = episode_classes.index(true_g)
            true_score = float(s[true_l].item())
            tmp = s.clone()
            tmp[true_l] = -1e9
            margin = float(true_score - tmp.max().item())

            all_rows.append({
                "episode_id": ep_id, "query_id": i,
                "sample_id": str(query_df.iloc[i]["sample_id"]),
                "true_label": ID_TO_CLASS[true_g],
                "pred_label": ID_TO_CLASS[pred_g],
                "correct": int(true_g == pred_g),
                "score_true": true_score,
                "score_pred": float(s[pred_l].item()),
                "margin": margin,
            })

    safe_name = "RelationNet-R18-FrozenHead"
    base = f"pred_{safe_name}_r{args.ratio_name}_ts{args.train_shot}_es{args.eval_shot}_seed{args.seed}"
    out_csv = Path(args.out_dir) / f"{base}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    df_out = pd.DataFrame(all_rows)
    for col in ["method", "encoder", "pretrained", "train_mode", "ratio",
                "train_shot", "eval_shot", "seed", "checkpoint_selection"]:
        df_out[col] = ""
    df_out["method"] = safe_name
    df_out["encoder"] = "ResNet18"
    df_out["pretrained"] = "ImageNet"
    df_out["train_mode"] = "FrozenHead"
    df_out["ratio"] = args.ratio_name
    df_out["train_shot"] = args.train_shot
    df_out["eval_shot"] = args.eval_shot
    df_out["seed"] = args.seed
    df_out["checkpoint_selection"] = "final"
    df_out.to_csv(out_csv, index=False)

    acc = df_out["correct"].mean() * 100
    print(f"{safe_name}  r={args.ratio_name}  train_shot={args.train_shot}  "
          f"eval_shot={args.eval_shot}  seed={args.seed}  acc={acc:.2f}%")


if __name__ == "__main__":
    main()
