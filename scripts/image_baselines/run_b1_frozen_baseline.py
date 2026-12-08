#!/usr/bin/env python3
"""B1: 基于 frozen ResNet18 feature cache 跑 ProtoNet/SimpleShot/MatchingNet。"""
import argparse
from pathlib import Path
import pandas as pd
import torch

from common import set_seed, ID_TO_CLASS
from feature_store import FeatureStore
from methods_frozen import proto_predict, simpleshot_predict, matchingnet_predict


def get_episode_classes(support_df):
    tmp = support_df[["class_name", "class_id", "episode_class_id"]].drop_duplicates()
    tmp = tmp.sort_values("episode_class_id")
    return tmp["class_id"].astype(int).tolist()


def labels_from_df(df, device):
    return torch.tensor(df["class_id"].astype(int).tolist(), dtype=torch.long, device=device)


def run_episode(method, support_df, query_df, store, train_mean=None, device="cuda"):
    support_ids = support_df["sample_id"].tolist()
    query_ids = query_df["sample_id"].tolist()

    support_z = store.get(support_ids).to(device)
    query_z = store.get(query_ids).to(device)
    support_y = labels_from_df(support_df, device)
    query_y = labels_from_df(query_df, device)

    episode_classes = get_episode_classes(support_df)

    if method == "ImageProtoNet-R18-Frozen":
        pred, scores, _ = proto_predict(support_z, support_y, query_z, episode_classes)
    elif method == "SimpleShot-R18-Frozen":
        pred, scores = simpleshot_predict(support_z, support_y, query_z, episode_classes,
                                          train_mean=train_mean)
    elif method == "MatchingNet-R18-Frozen":
        pred, scores = matchingnet_predict(support_z, support_y, query_z, episode_classes)
    else:
        raise ValueError(f"Unknown method: {method}")

    rows = []
    local_true = torch.tensor(
        [episode_classes.index(int(y.item())) for y in query_y],
        dtype=torch.long, device=device,
    )

    pred_local_tensor = scores.argmax(1)

    for i in range(len(query_df)):
        true_global = int(query_y[i].item())
        pred_global = int(pred[i].item())
        true_local = int(local_true[i].item())
        pred_local = int(pred_local_tensor[i].item())

        s = scores[i]
        true_score = float(s[true_local].item())
        tmp = s.clone()
        tmp[true_local] = -1e9
        margin = float(true_score - tmp.max().item())

        rows.append({
            "episode_id": int(query_df.iloc[i]["episode_id"]),
            "query_id": i,
            "sample_id": str(query_df.iloc[i]["sample_id"]),
            "true_label": ID_TO_CLASS[true_global],
            "pred_label": ID_TO_CLASS[pred_global],
            "correct": int(true_global == pred_global),
            "score_true": true_score,
            "score_pred": float(s[pred_local].item()),
            "margin": margin,
        })

    return rows, query_z.detach().cpu(), query_y.detach().cpu(), pred.detach().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--ratio", required=True)
    ap.add_argument("--shot", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out_dir", default="reports/raga_image_baselines_v1/raw")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ep_df = pd.read_parquet(args.episodes)
    store = FeatureStore(args.features, device=device)

    # train_mean for SimpleShot: all support samples in the support pool
    train_mean = None
    if args.method == "SimpleShot-R18-Frozen":
        all_support_ids = ep_df[ep_df["role"] == "support"]["sample_id"].unique().tolist()
        train_mean = store.get_train_mean(all_support_ids).to(device)

    all_rows = []
    all_z, all_y, all_pred = [], [], []

    for ep_id, g in ep_df.groupby("episode_id"):
        support_df = g[g["role"] == "support"].sort_values(["episode_class_id", "shot_index"])
        query_df = g[g["role"] == "query"].sort_values(["episode_class_id", "shot_index"])

        rows, z, y, pred = run_episode(
            args.method, support_df, query_df, store,
            train_mean=train_mean, device=device,
        )
        all_rows.extend(rows)
        all_z.append(z)
        all_y.append(y)
        all_pred.append(pred)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    safe_method = args.method.replace(" ", "-").replace("/", "-")
    out_csv = out_dir / f"pred_{safe_method}_r{args.ratio}_s{args.shot}_seed{args.seed}.csv"

    df_out = pd.DataFrame(all_rows)
    df_out["method"] = args.method
    df_out["encoder"] = "ResNet18"
    df_out["pretrained"] = "ImageNet"
    df_out["train_mode"] = "Frozen"
    df_out["ratio"] = args.ratio
    df_out["shot"] = args.shot
    df_out["seed"] = args.seed
    df_out.to_csv(out_csv, index=False)

    # save embeddings
    emb_dir = Path("outputs/raga_image_baselines_v1/embeddings")
    emb_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "query_embeddings": torch.cat(all_z, dim=0),
        "query_labels": torch.cat(all_y, dim=0),
        "pred_labels": torch.cat(all_pred, dim=0),
    }, emb_dir / f"emb_{safe_method}_r{args.ratio}_s{args.shot}_seed{args.seed}.pt")

    acc = df_out["correct"].mean() * 100
    print(f"{args.method}  r={args.ratio}  shot={args.shot}  seed={args.seed}  "
          f"acc={acc:.2f}%  ({df_out['correct'].sum()}/{len(df_out)})")


if __name__ == "__main__":
    main()
