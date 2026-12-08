#!/usr/bin/env python3
"""B0.75: 预提取 frozen ImageNet ResNet18 avgpool 512-d 特征。"""
import argparse
from pathlib import Path
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader

CLASS_NAMES = ["EP-3E", "F18", "F22", "F35", "IDF", "QQY"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASS_NAMES)}


def load_index(path):
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    # keep train + val + test, all 6 seen classes
    df = df[df["class_name"].isin(CLASS_NAMES)].copy()
    df = df[df["split"].isin(["train", "val", "test"])].copy()
    df = df.sort_values("sample_id").reset_index(drop=True)
    return df


class ISARImageDataset(Dataset):
    def __init__(self, df, image_size=224):
        self.df = df.reset_index(drop=True)
        self.image_size = image_size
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
        return x, str(r["sample_id"])


def build_resnet18_avgpool(device):
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def extract_features(model, loader, device):
    all_features = []
    all_sample_ids = []
    for x, sample_ids in tqdm(loader, desc="Extracting frozen R18 features"):
        x = x.to(device, non_blocking=True)
        z = model(x)              # [B, 512]
        z = F.normalize(z, dim=-1)
        all_features.append(z.cpu())
        all_sample_ids.extend(sample_ids)
    features = torch.cat(all_features, dim=0)
    return all_sample_ids, features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", default="outputs/raga_image_baselines_v1/embeddings/frozen_r18_imagenet_224_features.pt")
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_index(args.index)

    # path audit
    missing_paths = [p for p in df["image_path"].tolist() if not Path(p).exists()]
    if missing_paths:
        raise FileNotFoundError(f"Missing image paths: {len(missing_paths)}")

    ds = ISARImageDataset(df, image_size=args.image_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = build_resnet18_avgpool(device)

    sample_ids, features = extract_features(model, loader, device)

    # align metadata by sample_ids order from dataloader
    id_to_row = {str(r["sample_id"]): r for _, r in df.iterrows()}
    class_names, class_ids, image_paths, phi_list, theta_list, split_list = [], [], [], [], [], []

    for sid in sample_ids:
        r = id_to_row[sid]
        class_names.append(r["class_name"])
        class_ids.append(CLASS_TO_ID[r["class_name"]])
        image_paths.append(r["image_path"])
        phi_list.append(float(r["phi"]))
        theta_list.append(float(r["theta"]) if "theta" in r and pd.notna(r["theta"]) else float("nan"))
        split_list.append(r["split"])

    payload = {
        "encoder": "resnet18",
        "pretrained": "imagenet",
        "image_size": args.image_size,
        "feature_type": "avgpool_512",
        "normalize": True,
        "sample_ids": sample_ids,  # list of strings
        "features": features.float(),
        "class_names": class_names,
        "class_ids": torch.tensor(class_ids, dtype=torch.long),
        "image_paths": image_paths,
        "phi": torch.tensor(phi_list, dtype=torch.float32),
        "theta": torch.tensor(theta_list, dtype=torch.float32),
        "split": split_list,
    }

    torch.save(payload, out_path)

    audit = []
    audit.append("# Frozen ResNet18 Feature Cache Audit\n")
    audit.append(f"Output: `{out_path}`")
    audit.append(f"Images encoded: {len(sample_ids)}")
    audit.append(f"Feature shape: {tuple(features.shape)}")
    audit.append(f"Feature norm mean: {features.norm(dim=1).mean().item():.6f}")
    audit.append(f"Feature norm std: {features.norm(dim=1).std().item():.6f}")
    audit.append("\n## Counts by class")
    for c in CLASS_NAMES:
        n = sum(1 for cn in class_names if cn == c)
        audit.append(f"- {c}: {n}")
    audit.append("\n## Counts by split")
    for sp in ["train", "val", "test"]:
        n = sum(1 for s in split_list if s == sp)
        audit.append(f"- {sp}: {n}")

    audit_path = out_path.parent / "FEATURE_AUDIT.md"
    audit_path.write_text("\n".join(audit), encoding="utf-8")
    print(f"Saved feature cache: {out_path}")
    print(f"Saved audit: {audit_path}")


if __name__ == "__main__":
    main()
