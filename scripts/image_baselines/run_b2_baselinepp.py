#!/usr/bin/env python3
"""B2-B: Baseline++-R18-FT — train ResNet18 layer4 + cosine classifier."""
import argparse
from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader

from common import set_seed, l2n, CLASS_NAMES, CLASS_TO_ID, ID_TO_CLASS


class CosineClassifier(nn.Module):
    def __init__(self, dim=512, num_classes=6, scale=10.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, dim))
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def forward(self, x):
        x = l2n(x)
        w = l2n(self.weight)
        return self.scale * torch.matmul(x, w.T)


def build_resnet18_encoder(device):
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = nn.Identity()
    # freeze lower layers
    for name, p in model.named_parameters():
        if not name.startswith("layer4"):
            p.requires_grad_(False)
    model.to(device)
    return model


class ISARTrainDataset(Dataset):
    def __init__(self, df, image_size=224, train=True):
        self.df = df.reset_index(drop=True)
        self.tfm = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        img = Image.open(r["image_path"]).convert("RGB")
        x = self.tfm(img)
        y = CLASS_TO_ID[r["class_name"]]
        return x, y, str(r["sample_id"])


def get_episode_classes(support_df):
    tmp = support_df[["class_name", "class_id", "episode_class_id"]].drop_duplicates()
    tmp = tmp.sort_values("episode_class_id")
    return tmp["class_id"].astype(int).tolist()


@torch.no_grad()
def encode_dataset(model, ds, device):
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
    all_z, all_y = [], []
    for x, y, _ in loader:
        x = x.to(device)
        z = l2n(model(x))
        all_z.append(z.cpu())
        all_y.append(y)
    return torch.cat(all_z, dim=0).to(device), torch.cat(all_y, dim=0).to(device)


@torch.no_grad()
def encode_batch(model, paths, tfm, device):
    xs = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        xs.append(tfm(img))
    x = torch.stack(xs).to(device)
    return l2n(model(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--ratio", type=float, required=True)
    ap.add_argument("--ratio_name", required=True)
    ap.add_argument("--eval_shot", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--train_steps", type=int, default=1000)
    ap.add_argument("--lr_layer4", type=float, default=1e-5)
    ap.add_argument("--lr_clf", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out_dir", default="reports/raga_image_baselines_v1/raw")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # build train pool subset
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

    # build model
    model = build_resnet18_encoder(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"R18 trainable params: {trainable_params}")

    clf = CosineClassifier(dim=512, num_classes=6).to(device)
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr_layer4},
        {"params": clf.parameters(), "lr": args.lr_clf},
    ], weight_decay=args.wd)

    # train
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = ISARTrainDataset(train_subset, train=True)
    train_loader = DataLoader(train_ds, batch_size=min(args.batch_size, len(train_ds)),
                              shuffle=True, num_workers=2, pin_memory=True)
    n_batches = len(train_loader)

    print(f"Training Baseline++: {len(train_subset)} samples, {args.train_steps} steps")
    step = 0
    while step < args.train_steps:
        for x, y, _ in train_loader:
            if step >= args.train_steps:
                break
            x, y = x.to(device), y.to(device)
            z = model(x)
            logits = clf(z)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % 200 == 0:
                print(f"  step {step}: loss={float(loss.item()):.4f}")

    model.eval()
    clf.eval()

    # Save checkpoint for feature extraction
    ckpt_dir = Path(f"outputs/raga_image_baselines_v1/checkpoints/baselinepp_r18_ft/5pct_s1/seed{args.seed}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "clf_state_dict": clf.state_dict(),
        "method": "Baseline++-R18-FT",
        "arch": "resnet18",
        "seed": args.seed,
        "ratio": args.ratio_name,
        "shot": args.eval_shot,
    }, ckpt_dir / "model.pt")
    print(f"Checkpoint saved to {ckpt_dir / 'model.pt'}")

    # evaluate on episodes
    ep_df = pd.read_parquet(args.episodes)
    all_rows = []

    for ep_id, g in ep_df.groupby("episode_id"):
        support_df = g[g["role"] == "support"].sort_values(["episode_class_id", "shot_index"])
        query_df = g[g["role"] == "query"].sort_values(["episode_class_id", "shot_index"])

        query_ids = query_df["sample_id"].tolist()
        query_z = encode_batch(model, query_df["image_path"].tolist(), tfm, device)
        query_y = torch.tensor(query_df["class_id"].astype(int).tolist(),
                               dtype=torch.long, device=device)

        episode_classes = get_episode_classes(support_df)
        logits = clf(query_z)
        scores = logits[:, episode_classes]

        pred_local = scores.argmax(1)
        pred_global = torch.tensor([episode_classes[i] for i in pred_local.tolist()],
                                   device=device, dtype=torch.long)

        for i in range(len(query_df)):
            true_g = int(query_y[i].item())
            pred_g = int(pred_global[i].item())
            pred_l = int(pred_local[i].item())
            s = scores[i]
            true_l = episode_classes.index(true_g)
            true_score = float(s[true_l].item())
            tmp = s.clone(); tmp[true_l] = -1e9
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

    safe_name = "Baseline++-R18-FT"
    out_csv = Path(args.out_dir) / f"pred_{safe_name}_r{args.ratio_name}_s{args.eval_shot}_seed{args.seed}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(all_rows)
    for col in ["method", "encoder", "pretrained", "train_mode", "ratio",
                "train_shot", "eval_shot", "seed", "checkpoint_selection"]:
        df_out[col] = ""
    df_out["method"] = safe_name
    df_out["encoder"] = "ResNet18"
    df_out["pretrained"] = "ImageNet"
    df_out["train_mode"] = "FT-layer4"
    df_out["ratio"] = args.ratio_name
    df_out["train_shot"] = "N/A"
    df_out["eval_shot"] = args.eval_shot
    df_out["seed"] = args.seed
    df_out["checkpoint_selection"] = "final"
    df_out.to_csv(out_csv, index=False)
    acc = df_out["correct"].mean() * 100
    print(f"{safe_name}  r={args.ratio_name}  eval_shot={args.eval_shot}  seed={args.seed}  acc={acc:.2f}%")


if __name__ == "__main__":
    main()
