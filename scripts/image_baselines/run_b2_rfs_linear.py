#!/usr/bin/env python3
"""B2-A: RFS-linear-R18-Frozen — frozen ResNet18 512-d feature + linear classifier."""
import argparse
from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import set_seed, l2n, CLASS_NAMES, CLASS_TO_ID, ID_TO_CLASS
from feature_store import FeatureStore


class LinearClassifier(nn.Module):
    def __init__(self, dim=512, num_classes=6):
        super().__init__()
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        return self.fc(l2n(x))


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
    ap.add_argument("--eval_shot", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--train_steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out_dir", default="reports/raga_image_baselines_v1/raw")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # load index, select train pool
    idx = pd.read_parquet(args.index)
    idx = idx[idx["class_name"].isin(CLASS_NAMES)]
    train_pool = idx[idx["split"] == "train"]

    # low-resource subset
    rng = torch.Generator().manual_seed(args.seed)
    parts = []
    for cls in CLASS_NAMES:
        g = train_pool[train_pool["class_name"] == cls]
        k = max(1, int(round(len(g) * args.ratio)))
        idx_sel = torch.randperm(len(g), generator=rng)[:k].tolist()
        parts.append(g.iloc[idx_sel])
    train_subset = pd.concat(parts, ignore_index=True)

    store = FeatureStore(args.features, device=device)
    train_ids = train_subset["sample_id"].tolist()
    train_z = store.get(train_ids).to(device)
    train_y = torch.tensor(
        train_subset["class_name"].map(CLASS_TO_ID).astype(int).tolist(),
        dtype=torch.long, device=device)

    # build classifier and train
    model = LinearClassifier(dim=512, num_classes=6).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n = len(train_y)
    bs = min(args.batch_size, n)

    print(f"Training RFS-linear: {n} samples, {args.train_steps} steps, bs={bs}")
    for step in range(args.train_steps):
        perm = torch.randperm(n, device=device)
        total_loss = 0.0
        for i in range(0, n, bs):
            idx_b = perm[i:i+bs]
            logits = model(train_z[idx_b])
            loss = F.cross_entropy(logits, train_y[idx_b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
        if step % 100 == 0:
            print(f"  step {step}: loss={total_loss:.4f}")

    model.eval()

    # evaluate on episodes
    ep_df = pd.read_parquet(args.episodes)
    all_rows = []

    for ep_id, g in ep_df.groupby("episode_id"):
        support_df = g[g["role"] == "support"].sort_values(["episode_class_id", "shot_index"])
        query_df = g[g["role"] == "query"].sort_values(["episode_class_id", "shot_index"])

        query_ids = query_df["sample_id"].tolist()
        query_z = store.get(query_ids).to(device)
        query_y = torch.tensor(
            query_df["class_id"].astype(int).tolist(),
            dtype=torch.long, device=device)

        episode_classes = get_episode_classes(support_df)
        logits = model(query_z)
        scores = logits[:, episode_classes]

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

    out_csv = Path(args.out_dir) / f"pred_RFS-linear-R18-Frozen_r{args.ratio_name}_s{args.eval_shot}_seed{args.seed}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(all_rows)
    for col in ["method", "encoder", "pretrained", "train_mode", "ratio",
                "train_shot", "eval_shot", "seed", "checkpoint_selection"]:
        df_out[col] = ""
    df_out["method"] = "RFS-linear-R18-Frozen"
    df_out["encoder"] = "ResNet18"
    df_out["pretrained"] = "ImageNet"
    df_out["train_mode"] = "Frozen"
    df_out["ratio"] = args.ratio_name
    df_out["train_shot"] = "N/A"
    df_out["eval_shot"] = args.eval_shot
    df_out["seed"] = args.seed
    df_out["checkpoint_selection"] = "final"
    df_out.to_csv(out_csv, index=False)

    acc = df_out["correct"].mean() * 100
    print(f"RFS-linear-R18-Frozen  r={args.ratio_name}  eval_shot={args.eval_shot}  "
          f"seed={args.seed}  acc={acc:.2f}%  ({df_out['correct'].sum()}/{len(df_out)})")


if __name__ == "__main__":
    main()
