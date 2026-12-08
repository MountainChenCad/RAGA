#!/usr/bin/env python3
"""ResNet-18 ProtoNet baseline on ISAR images for the main comparison."""
import os, sys, time, copy, argparse
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ); sys.path.insert(0, os.path.join(PROJ, "scripts"))
from models.raga.proto_head import ProtoClassifier
from episodes.episode_sampler import EpisodeSampler

ISAR_JPEG_BASE = os.path.join(PROJ, "data", "simulated", "isar")
ISAR_IDX = os.path.join(PROJ, "data", "processed", "raga", "graphs", "isar_graph_index.parquet")
N_WAY, Q_QUERY = 5, 10; TRAIN_EPS = 3000; VAL_EPS, TEST_EPS = 40, 100


class ISARImageDataset(Dataset):
    def __init__(self, idx_df, jpeg_base, transform=None):
        self.df = idx_df; self.base = jpeg_base; self.transform = transform
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        from PIL import Image
        # JPEG split by class_split: base classes in train/, novel classes in test/
        split = "train" if row["class_split"] == "train_class" else "test"
        fname = f"{row['class_name']}_isar_theta_{int(row['theta'])}_phi_{int(row['phi'])}.jpg"
        fpath = os.path.join(self.base, split, row["class_name"], fname)
        img = Image.open(fpath).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, row["class_name"], row.name


class ResNet18Encoder(nn.Module):
    def __init__(self, out_dim=128, pretrained=True):
        super().__init__()
        resnet = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # remove FC
        self.proj = nn.Sequential(nn.Linear(512, out_dim), nn.LayerNorm(out_dim))
    def forward(self, x):
        feat = self.backbone(x).flatten(1)
        return F.normalize(self.proj(feat), dim=-1)


def train_resnet_proto(enc, loader_cache, ii, dev, samp_tr, samp_va, train_eps, val_eps):
    enc.train(); pro = ProtoClassifier().to(dev)
    opt = torch.optim.AdamW([
        {"params": enc.backbone.parameters(), "lr": 1e-4},
        {"params": enc.proj.parameters(), "lr": 1e-3},
        {"params": pro.parameters(), "lr": 1e-3},
    ], weight_decay=1e-4)
    bv, bs = 0, None
    for step in range(train_eps):
        enc.train(); opt.zero_grad()
        si, qi, _ = samp_tr.sample(N_WAY, 1, Q_QUERY)
        sg = torch.stack([loader_cache[i] for i in si]).to(dev)
        qg = torch.stack([loader_cache[i] for i in qi]).to(dev)
        sc = [ii.loc[i, "class_name"] for i in si]; ch = sorted(set(sc))
        cm = {c: i for i, c in enumerate(ch)}
        sl = torch.tensor([cm[c] for c in sc], dtype=torch.long).to(dev)
        qc = [ii.loc[i, "class_name"] for i in qi]; ql = torch.tensor([cm[c] for c in qc]).to(dev)
        z_s = enc(sg); z_q = enc(qg)
        lo, _ = pro(z_s, sl, len(ch), z_q)
        nn.CrossEntropyLoss()(lo, ql).backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 5.0); opt.step()
        if (step+1)%400==0 or step==train_eps-1:
            enc.eval(); va=0
            for _ in range(val_eps):
                si2,qi2,_ = samp_va.sample(N_WAY,1,Q_QUERY)
                sg2=torch.stack([loader_cache[i] for i in si2]).to(dev)
                qg2=torch.stack([loader_cache[i] for i in qi2]).to(dev)
                sc2=[ii.loc[i,"class_name"] for i in si2]; ch2=sorted(set(sc2))
                cm2={c:i for i,c in enumerate(ch2)}
                sl2=torch.tensor([cm2[c] for c in sc2],dtype=torch.long).to(dev)
                qc2=[ii.loc[i,"class_name"] for i in qi2]; ql2=torch.tensor([cm2[c] for c in qc2])
                with torch.no_grad():
                    z_s2=enc(sg2); z_q2=enc(qg2)
                    lo2,_=pro(z_s2,sl2,len(ch2),z_q2)
                    va+=(lo2.argmax(-1).cpu()==ql2).float().mean().item()
            va/=val_eps; print(f"  step{step+1}: val={va:.2%}")
            if va>bv: bv=va; bs=copy.deepcopy(enc.state_dict())
    enc.load_state_dict(bs); return enc, bv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=str, default="0,1,2"); p.add_argument("--device", default="cuda:0")
    p.add_argument("--pretrained", type=int, default=1)
    args = p.parse_args()
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",")]
    pretrained = bool(args.pretrained)
    tag = f"resnet18_{'imagenet' if pretrained else 'scratch'}"
    print(f"ResNet18-Proto: pretrained={pretrained} seeds={seeds} dev={dev}")

    transform = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
                                     transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

    ii = pd.read_parquet(ISAR_IDX); ii = ii[ii["graph_valid"]]
    dataset = ISARImageDataset(ii, ISAR_JPEG_BASE, transform=transform)

    results = []
    for seed in seeds:
        print(f"\nSeed {seed}"); t0 = time.time()
        enc = ResNet18Encoder(pretrained=pretrained).to(dev)

        # Preload images as tensors for fast episodic sampling
        loader_cache = {}
        for i in range(len(dataset)):
            img, _, _ = dataset[i]; loader_cache[i] = img

        samp_tr = EpisodeSampler(ii, "phi_holdout", support_split="train", query_split="unused", seed=seed)
        samp_va = EpisodeSampler(ii, "phi_holdout", support_split="train", query_split="unused", seed=seed+500)
        samp_te = EpisodeSampler(ii, "phi_holdout", support_split="train", query_split="unused", seed=seed+1000)

        enc, bv = train_resnet_proto(enc, loader_cache, ii, dev, samp_tr, samp_va, TRAIN_EPS, VAL_EPS)
        print(f"  best_val={bv:.2%} ({time.time()-t0:.0f}s)")

        # Test
        enc.eval(); pro = ProtoClassifier().to(dev); accs = []
        with torch.no_grad():
            for _ in range(TEST_EPS):
                si,qi,_ = samp_te.sample(N_WAY,1,Q_QUERY)
                sg=torch.stack([loader_cache[i] for i in si]).to(dev)
                qg=torch.stack([loader_cache[i] for i in qi]).to(dev)
                sc=[ii.loc[i,"class_name"] for i in si]; ch=sorted(set(sc))
                cm={c:i for i,c in enumerate(ch)}
                sl=torch.tensor([cm[c] for c in sc],dtype=torch.long).to(dev)
                qc=[ii.loc[i,"class_name"] for i in qi]; ql=torch.tensor([cm[c] for c in qc])
                z_s=enc(sg); z_q=enc(qg); lo,_=pro(z_s,sl,len(ch),z_q)
                accs.append((lo.argmax(-1).cpu()==ql).float().mean().item())
        mean_acc = float(np.mean(accs))
        print(f"  Test: {mean_acc:.2%}±{np.std(accs):.2%}")
        results.append({"seed": seed, "acc": mean_acc})

    df = pd.DataFrame(results)
    BASE = os.path.join(PROJ, "reports/raga")
    df.to_csv(f"{BASE}/raw/baseline_resnet18_proto_per_seed.csv", index=False)
    print(f"\nResNet18-Proto ({tag}): {df['acc'].mean():.2%}±{df['acc'].std():.2%}")

    # Summary for table
    t8 = pd.DataFrame([{
        "method": f"ResNet18-Proto-{'ImageNet' if pretrained else 'Scratch'}",
        "input": "ISAR JPEG 224×224", "pretrain": "ImageNet" if pretrained else "none",
        "ratio": 0.05, "shot": 1, "mean_acc": df['acc'].mean(), "std_acc": df['acc'].std(),
        "n_seeds": len(seeds)
    }])
    t8.to_csv(f"{BASE}/tables/baseline_isar_image_fewshot.csv", index=False)

if __name__ == "__main__":
    main()
