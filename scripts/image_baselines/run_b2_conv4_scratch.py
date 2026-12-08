#!/usr/bin/env python3
"""B2-C: ImageProtoNet-Conv4-Scratch — Conv4 from scratch episodic training."""
import argparse
from pathlib import Path
import random
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from common import set_seed, l2n, cosine_scores, CLASS_NAMES, CLASS_TO_ID, ID_TO_CLASS


class Conv4Encoder(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        channels = [3, 64, 64, 64, 64]
        layers = []
        for i in range(4):
            layers += [
                nn.Conv2d(channels[i], channels[i+1], 3, padding=1),
                nn.BatchNorm2d(channels[i+1]),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        self.backbone = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(64, out_dim)

    def forward(self, x):
        h = self.backbone(x)
        h = self.pool(h).flatten(1)
        return l2n(self.proj(h))


def get_tfm():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def load_batch(paths, tfm, device):
    xs = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        xs.append(tfm(img))
    return torch.stack(xs).to(device)


def sample_train_episodes(support_pool_df, n_way, shot, q_per_class, n_episodes, seed):
    rng = random.Random(seed)
    classes = sorted(set(support_pool_df["class_name"]))
    n_per_cls = min(len(support_pool_df[support_pool_df["class_name"] == c]) for c in classes)
    q_train = max(2, min(q_per_class, n_per_cls - shot))
    print(f"  Train episodes: shot={shot}, q={q_train} (pool={n_per_cls}/class)")
    episodes = []
    for ep in range(n_episodes):
        ep_classes = rng.sample(classes, n_way)
        s_paths, q_paths = [], []
        s_y, q_y = [], []
        ok = True
        for cls in ep_classes:
            sg = support_pool_df[support_pool_df["class_name"] == cls]
            if len(sg) < shot + q_train:
                ok = False; break
            sample = sg.sample(n=shot + q_train, replace=False,
                               random_state=rng.randint(0, 10**9))
            s_paths.extend(sample.iloc[:shot]["image_path"].tolist())
            q_paths.extend(sample.iloc[shot:shot + q_train]["image_path"].tolist())
            s_y.extend([CLASS_TO_ID[cls]] * shot)
            q_y.extend([CLASS_TO_ID[cls]] * q_train)
        if ok and len(set(s_y)) == n_way:
            episodes.append({
                "s_paths": s_paths, "q_paths": q_paths,
                "s_y": s_y, "q_y": q_y,
                "classes": [CLASS_TO_ID[c] for c in ep_classes],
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
    ap.add_argument("--ratio", type=float, required=True)
    ap.add_argument("--ratio_name", required=True)
    ap.add_argument("--train_shot", type=int, required=True)
    ap.add_argument("--eval_shot", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--train_eps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--out_dir", default="reports/raga_image_baselines_v1/raw")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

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

    train_eps = sample_train_episodes(
        train_subset, n_way=5, shot=args.train_shot, q_per_class=5,
        n_episodes=args.train_eps, seed=args.seed)
    print(f"Generated {len(train_eps)} training episodes")

    model = Conv4Encoder(out_dim=128).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Conv4 params: {n_params}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    tfm = get_tfm()

    for ep_idx, ep in enumerate(train_eps):
        s_x = load_batch(ep["s_paths"], tfm, device)
        q_x = load_batch(ep["q_paths"], tfm, device)
        s_z = model(s_x)
        q_z = model(q_x)
        s_y = torch.tensor(ep["s_y"], dtype=torch.long, device=device)

        protos = []
        for c in ep["classes"]:
            protos.append(s_z[s_y == c].mean(0))
        protos = l2n(torch.stack(protos, 0))

        scores = cosine_scores(q_z, protos)
        q_y = torch.tensor(ep["q_y"], dtype=torch.long, device=device)
        local_q_y = torch.tensor([ep["classes"].index(int(y.item())) for y in q_y],
                                 dtype=torch.long, device=device)
        loss = F.cross_entropy(scores, local_q_y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep_idx % 500 == 0:
            print(f"  ep {ep_idx}: loss={float(loss.item()):.4f}")

    model.eval()

    # Save checkpoint for feature extraction
    ckpt_dir = Path(f"outputs/raga_image_baselines_v1/checkpoints/protonet_conv4_scratch/5pct_s1/seed{args.seed}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "method": "ImageProtoNet-Conv4-Scratch",
        "arch": "conv4",
        "seed": args.seed,
        "ratio": args.ratio_name,
        "train_shot": args.train_shot,
        "eval_shot": args.eval_shot,
    }, ckpt_dir / "model.pt")
    print(f"Checkpoint saved to {ckpt_dir / 'model.pt'}")

    ep_df = pd.read_parquet(args.episodes)
    all_rows = []

    for ep_id, g in ep_df.groupby("episode_id"):
        support_df = g[g["role"] == "support"].sort_values(["episode_class_id", "shot_index"])
        query_df = g[g["role"] == "query"].sort_values(["episode_class_id", "shot_index"])

        s_x = load_batch(support_df["image_path"].tolist(), tfm, device)
        q_x = load_batch(query_df["image_path"].tolist(), tfm, device)

        with torch.no_grad():
            s_z = model(s_x)
            q_z = model(q_x)

        s_y = torch.tensor(support_df["class_id"].astype(int).tolist(),
                           dtype=torch.long, device=device)
        q_y = torch.tensor(query_df["class_id"].astype(int).tolist(),
                           dtype=torch.long, device=device)

        episode_classes = get_episode_classes(support_df)
        protos = []
        for c in episode_classes:
            protos.append(s_z[s_y == c].mean(0))
        protos = l2n(torch.stack(protos, 0))

        scores = cosine_scores(q_z, protos)
        pred_local = scores.argmax(1)
        pred_global = torch.tensor([episode_classes[i] for i in pred_local.tolist()],
                                   device=device, dtype=torch.long)

        for i in range(len(query_df)):
            true_g = int(q_y[i].item())
            pred_g = int(pred_global[i].item())
            pred_l = int(pred_local[i].item())
            s_i = scores[i]
            true_l = episode_classes.index(true_g)
            true_score = float(s_i[true_l].item())
            tmp = s_i.clone(); tmp[true_l] = -1e9
            margin = float(true_score - tmp.max().item())
            all_rows.append({
                "episode_id": ep_id, "query_id": i,
                "sample_id": str(query_df.iloc[i]["sample_id"]),
                "true_label": ID_TO_CLASS[true_g],
                "pred_label": ID_TO_CLASS[pred_g],
                "correct": int(true_g == pred_g),
                "score_true": true_score,
                "score_pred": float(s_i[pred_l].item()),
                "margin": margin,
            })

    safe_name = "ImageProtoNet-Conv4-Scratch"
    out_csv = Path(args.out_dir) / f"pred_{safe_name}_r{args.ratio_name}_ts{args.train_shot}_es{args.eval_shot}_seed{args.seed}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(all_rows)
    for col in ["method", "encoder", "pretrained", "train_mode", "ratio",
                "train_shot", "eval_shot", "seed", "checkpoint_selection"]:
        df_out[col] = ""
    df_out["method"] = safe_name
    df_out["encoder"] = "Conv4"
    df_out["pretrained"] = "None"
    df_out["train_mode"] = "Scratch"
    df_out["ratio"] = args.ratio_name
    df_out["train_shot"] = args.train_shot
    df_out["eval_shot"] = args.eval_shot
    df_out["seed"] = args.seed
    df_out["checkpoint_selection"] = "final"
    df_out.to_csv(out_csv, index=False)
    acc = df_out["correct"].mean() * 100
    print(f"{safe_name}  r={args.ratio_name}  train_shot={args.train_shot}  eval_shot={args.eval_shot}  seed={args.seed}  acc={acc:.2f}%")


if __name__ == "__main__":
    main()
