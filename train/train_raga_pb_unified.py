#!/usr/bin/env python3
"""
RAGA-PB Unified Training Script.

每次 run 自动保存:
  outputs/raga_pb/runs/{experiment_id}/
    config.yaml
    metrics.json
    enc_isar_best.pt
    lpt.pt
    eval_cache.pt
    eval_episodes.json
    subset_ids.json

用法:
  python train/train_raga_pb_unified.py --ratio 0.05 --shot 1 --seed 0 --device cuda:0
  python train/train_raga_pb_unified.py --ratios 0.05,1.0 --shots 1,5 --seeds 0,1,2 --device cuda:0
"""

import os, sys, time, copy, json, yaml
from collections import defaultdict
import numpy as np, pandas as pd
import torch, torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader as PygLoader
from datetime import datetime

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "scripts"))
from models.raga.gine_encoder import GINEEncoder
from models.raga.proto_head import ProtoClassifier
from models.raga.raga_pb import HRRPSourcePrototypeBank
from episodes.episode_sampler import EpisodeSampler

ISAR_GD = os.path.join(PROJ, "data/processed/raga/graphs/isar")
ISAR_IDX = os.path.join(PROJ, "data/processed/raga/graphs/isar_graph_index.parquet")
RUNS_DIR = os.path.join(PROJ, "outputs/raga_pb/runs")
os.makedirs(RUNS_DIR, exist_ok=True)

N_WAY, Q_QUERY = 5, 10
TRAIN_EPS = 3000
VAL_EPS, TEST_EPS = 40, 100


# ============================================================
class LinearLPT(nn.Module):
    def __init__(self, dim=128): super().__init__(); self.W = nn.Linear(dim, dim, bias=False)
    def forward(self, x): return F.normalize(self.W(x), dim=-1)


def train_linear_lpt(p_h, p_i, dev, epochs=500, lr=1e-3):
    lpt = LinearLPT().to(dev); lpt.train(); ph, pi = p_h.to(dev), p_i.to(dev)
    opt = torch.optim.AdamW(lpt.parameters(), lr=lr)
    for ep in range(epochs):
        opt.zero_grad(); loss = (1 - F.cosine_similarity(lpt(ph), pi)).mean()
        loss.backward(); opt.step()
    lpt.eval(); return lpt


# ============================================================
def build_split(ii, ratio, seed):
    train_idx = ii[ii["hard_split"] == "train"]
    if ratio >= 1.0:
        return train_idx, set(np.where(ii["hard_split"].values == "train")[0].tolist())
    classes = sorted(train_idx["class_name"].unique())
    target = max(len(classes), int(ratio * len(train_idx)))
    per_cls = target // len(classes)
    parts = []
    for cls in classes:
        cdf = train_idx[train_idx["class_name"] == cls]; n = min(per_cls, len(cdf))
        parts.append(cdf.sample(n, random_state=seed))
    result = pd.concat(parts); return result, set(result.index.tolist())


def preload_graphs(idx_df, graph_dir):
    cache = {}
    for i, row in idx_df.iterrows():
        cache[i] = torch.load(os.path.join(graph_dir, f"{row['sample_id']}.pt"), weights_only=False)
    return cache


# ============================================================
def train_isar_encoder(isar_cache, ii, dev, sampler_tr, sampler_va, train_eps, val_eps, k_shot):
    enc = GINEEncoder().to(dev); pro = ProtoClassifier().to(dev)
    opt = torch.optim.AdamW(list(enc.parameters())+list(pro.parameters()), lr=1e-3, weight_decay=1e-4)
    best_va, best_state, last_state = 0, None, None
    for step in range(train_eps):
        enc.train(); opt.zero_grad()
        si, qi, _ = sampler_tr.sample(N_WAY, k_shot, Q_QUERY)
        sg=[isar_cache[i].to(dev) for i in si]; qg=[isar_cache[i].to(dev) for i in qi]
        sc=[ii.loc[i,"class_name"] for i in si]; chosen=sorted(set(sc))
        cm={c:i for i,c in enumerate(chosen)}; sl=torch.tensor([cm[c] for c in sc],dtype=torch.long).to(dev)
        qc=[ii.loc[i,"class_name"] for i in qi]; ql=torch.tensor([cm[c] for c in qc]).to(dev)
        try: b=next(iter(PygLoader(sg+qg,batch_size=len(sg+qg),shuffle=False)))
        except: continue
        z,_=enc(b); lo,_=pro(z[:len(sg)],sl,len(chosen),z[len(sg):])
        nn.CrossEntropyLoss()(lo,ql).backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(),5.0); opt.step()
        if (step+1)%400==0 or step==train_eps-1:
            enc.eval(); va=0
            for _ in range(val_eps):
                si2,qi2,_=sampler_va.sample(N_WAY,k_shot,Q_QUERY)
                sg2=[isar_cache[i].to(dev) for i in si2]; qg2=[isar_cache[i].to(dev) for i in qi2]
                sc2=[ii.loc[i,"class_name"] for i in si2]; ch2=sorted(set(sc2))
                cm2={c:i for i,c in enumerate(ch2)}; sl2=torch.tensor([cm2[c] for c in sc2],dtype=torch.long).to(dev)
                qc2=[ii.loc[i,"class_name"] for i in qi2]; ql2=torch.tensor([cm2[c] for c in qc2])
                with torch.no_grad():
                    b2=next(iter(PygLoader(sg2+qg2,batch_size=len(sg2+qg2),shuffle=False)))
                    z2,_=enc(b2); lo2,_=pro(z2[:len(sg2)],sl2,len(ch2),z2[len(sg2):])
                    va+=(lo2.argmax(-1).cpu()==ql2).float().mean().item()
            va/=val_eps
            if va>best_va: best_va=va; best_state=copy.deepcopy(enc.state_dict())
            if step==train_eps-1: last_state=copy.deepcopy(enc.state_dict())
    enc.load_state_dict(best_state); return enc, best_va, best_state, last_state


# ============================================================
def build_eval_cache(enc_isar, isar_cache, ii, dev, te_samp, lpt, p_h_dict,
                      alpha, n_eps, k_shot):
    """生成 eval_cache.pt 并返回 per-episode metrics。"""
    enc_isar.eval(); lpt.eval()
    cache = {"episodes": [], "alpha_default": alpha, "k_shot": k_shot,
             "normalization": "l2", "classifier": "cosine"}
    accs_iso = []; accs_pb = []; corrected = 0; broken = 0

    with torch.no_grad():
        for ep_i in range(n_eps):
            si,qi,_=te_samp.sample(N_WAY,k_shot,Q_QUERY)
            sg=[isar_cache[i].to(dev) for i in si]; qg=[isar_cache[i].to(dev) for i in qi]
            sc=[ii.loc[i,"class_name"] for i in si]; chosen=sorted(set(sc))
            cm={c:i for i,c in enumerate(chosen)}; sl=torch.tensor([cm[c] for c in sc],dtype=torch.long).to(dev)
            qc=[ii.loc[i,"class_name"] for i in qi]; ql=torch.tensor([cm[c] for c in qc])
            b=next(iter(PygLoader(sg+qg,batch_size=len(sg+qg),shuffle=False)))
            z,_=enc_isar(b)
            z_s=F.normalize(z[:len(sg)],dim=-1); z_q=F.normalize(z[len(sg):],dim=-1)
            nw=len(chosen)

            p_support=torch.zeros(nw,128,device=dev)
            p_prior=torch.zeros(nw,128,device=dev)
            for k in range(nw):
                mask=sl==k
                p_support[k]=F.normalize(z_s[mask].mean(dim=0,keepdim=True),dim=-1)
                cls=chosen[k]
                if cls in p_h_dict:
                    p_prior[k]=F.normalize(lpt(p_h_dict[cls].unsqueeze(0).to(dev)).squeeze(0),dim=-1)
                else:
                    p_prior[k]=p_support[k]

            # ISAR-only logits
            logits_iso=torch.mm(z_q,p_support.T)
            # Fused logits
            fused=torch.zeros(nw,128,device=dev)
            for k in range(nw):
                fused[k]=F.normalize((1-alpha)*p_support[k]+alpha*p_prior[k],dim=-1)
            logits_pb=torch.mm(z_q,fused.T)

            accs_iso.append((logits_iso.argmax(-1).cpu()==ql).float().mean().item())
            accs_pb.append((logits_pb.argmax(-1).cpu()==ql).float().mean().item())

            pred_b=logits_iso.argmax(-1).cpu(); pred_a=logits_pb.argmax(-1).cpu()
            for qi in range(len(ql)):
                cb=(pred_b[qi]==ql[qi]).item(); ca=(pred_a[qi]==ql[qi]).item()
                if not cb and ca: corrected+=1
                elif cb and not ca: broken+=1

            cache["episodes"].append({
                "episode_id": ep_i,
                "class_ids": chosen,
                "query_embeddings": z_q.cpu(),
                "query_labels": ql.cpu(),
                "support_prototypes": p_support.cpu(),
                "translated_hrrp_priors": p_prior.cpu(),
                "support_sample_ids": [int(x) for x in np.atleast_1d(si)],
                "query_sample_ids": [int(x) for x in np.atleast_1d(qi)],
            })

    return cache, accs_iso, accs_pb, corrected, broken


# ============================================================
def evaluate_raga_pb_from_cache(eval_cache, alpha, eval_shuffle=False, shuffle_seed=0):
    """从 eval_cache 计算 SAPF 准确率 (offline, no encoder needed)."""
    accs = []; corrected = 0; broken = 0
    rng = np.random.RandomState(shuffle_seed) if eval_shuffle else None
    for ep in eval_cache["episodes"]:
        ql = ep["query_labels"]
        z_q = F.normalize(ep["query_embeddings"], dim=-1)
        p_support = F.normalize(ep["support_prototypes"], dim=-1)
        p_prior = F.normalize(ep["translated_hrrp_priors"], dim=-1)
        nw = p_support.size(0)

        if eval_shuffle and rng is not None:
            perm = list(range(nw)); rng.shuffle(perm); p_prior = p_prior[perm]

        fused = torch.zeros(nw, p_support.size(-1))
        for k in range(nw):
            fused[k] = F.normalize((1-alpha)*p_support[k] + alpha*p_prior[k], dim=-1)

        logits_before = torch.mm(z_q, p_support.T)
        logits_after = torch.mm(z_q, fused.T)
        accs.append((logits_after.argmax(-1) == ql).float().mean().item())
        pred_b = logits_before.argmax(-1); pred_a = logits_after.argmax(-1)
        for qi in range(len(ql)):
            cb = (pred_b[qi] == ql[qi]).item(); ca = (pred_a[qi] == ql[qi]).item()
            if not cb and ca: corrected += 1
            elif cb and not ca: broken += 1
    return {"accs": accs, "mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs)),
            "corrected": corrected, "broken": broken, "net_gain": corrected-broken}


def evaluate_isar_only(enc_isar, isar_cache, ii, dev, te_samp, n_eps, k_shot):
    enc_isar.eval(); pro = ProtoClassifier().to(dev); accs = []
    with torch.no_grad():
        for _ in range(n_eps):
            si,qi,_=te_samp.sample(N_WAY,k_shot,Q_QUERY)
            sg=[isar_cache[i].to(dev) for i in si]; qg=[isar_cache[i].to(dev) for i in qi]
            sc=[ii.loc[i,"class_name"] for i in si]; chosen=sorted(set(sc))
            cm={c:i for i,c in enumerate(chosen)}; sl=torch.tensor([cm[c] for c in sc],dtype=torch.long).to(dev)
            qc=[ii.loc[i,"class_name"] for i in qi]; ql=torch.tensor([cm[c] for c in qc])
            b=next(iter(PygLoader(sg+qg,batch_size=len(sg+qg),shuffle=False)))
            z,_=enc_isar(b); lo,_=pro(z[:len(sg)],sl,len(chosen),z[len(sg):])
            accs.append((lo.argmax(-1).cpu()==ql).float().mean().item())
    return accs


# ============================================================
def run_experiment(ratio, k_shot, seed, dev, run_dir, isar_cache, ii, hspb, classes_all, p_h_dict):
    """运行一个完整的 (ratio, shot, seed) 实验并保存所有产物。"""
    t0 = time.time()
    alpha = 0.3 * 1.0 / (k_shot + 1.0)
    split_seed = seed * 100 + 42
    subset, allowed = build_split(ii, ratio, split_seed)
    isar_train_idx = ii.loc[list(allowed)]
    pool_size = len(isar_train_idx)

    config = {"ratio": ratio, "k_shot": k_shot, "seed": seed, "split_seed": split_seed,
              "pool_size": pool_size, "alpha": alpha, "n_way": N_WAY, "q_query": Q_QUERY,
              "train_eps": TRAIN_EPS, "val_eps": VAL_EPS, "test_eps": TEST_EPS,
              "hspb_classes": classes_all, "device": str(dev),
              "timestamp": datetime.now().isoformat()}
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.dump(config, f)

    # Samplers
    tr_samp = EpisodeSampler(ii, "phi_holdout", support_split="train", query_split="unused",
                              seed=seed, allowed_train_indices=allowed if ratio<1.0 else None)
    va_samp = EpisodeSampler(ii, "phi_holdout", support_split="train", query_split="unused",
                              seed=seed+500)
    te_samp = EpisodeSampler(ii, "phi_holdout", support_split="train", query_split="unused",
                              seed=seed+1000)

    # Save subset IDs
    with open(os.path.join(run_dir, "subset_ids.json"), "w") as f:
        json.dump({"ratio": ratio, "pool_size": pool_size,
                   "sample_ids": [int(x) for x in isar_train_idx.index]}, f)

    # Train ISAR encoder
    print(f"    Training ISAR encoder ({k_shot}-shot)...")
    enc_isar, best_va, best_state, last_state = train_isar_encoder(
        isar_cache, ii, dev, tr_samp, va_samp, TRAIN_EPS, VAL_EPS, k_shot)
    print(f"    best_val={best_va:.2%}")

    # Build ISAR prototypes
    p_i_dict = {}
    enc_isar.eval()
    with torch.no_grad():
        for cls_name in classes_all:
            if cls_name not in isar_train_idx["class_name"].values: continue
            cls_rows = isar_train_idx[isar_train_idx["class_name"]==cls_name]
            embeds = []
            for i in cls_rows.index:
                if i not in isar_cache: continue
                g = isar_cache[i].to(dev)
                z,_ = enc_isar(next(iter(PygLoader([g], batch_size=1, shuffle=False))))
                embeds.append(F.normalize(z, dim=-1))
            if embeds:
                p_i_dict[cls_name] = F.normalize(
                    torch.cat(embeds, dim=0).mean(dim=0, keepdim=True), dim=-1).squeeze(0)

    # Train LPT
    train_cls = [c for c in classes_all if c in p_i_dict]
    ph = torch.stack([p_h_dict[c] for c in train_cls])
    pi = torch.stack([p_i_dict[c] for c in train_cls])
    lpt = train_linear_lpt(ph, pi, dev, epochs=500)

    # ISAR-only eval
    accs_iso = evaluate_isar_only(enc_isar, isar_cache, ii, dev, te_samp, TEST_EPS, k_shot)

    # Build eval cache + RAGA-PB eval
    eval_cache, accs_pb_cache, accs_pb, corr, brok = build_eval_cache(
        enc_isar, isar_cache, ii, dev, te_samp, lpt, p_h_dict,
        alpha, TEST_EPS, k_shot)

    # Offline: eval-shuffle
    r_shuf = evaluate_raga_pb_from_cache(eval_cache, alpha, eval_shuffle=True, shuffle_seed=seed+9999)

    # Save all
    torch.save(best_state, os.path.join(run_dir, "enc_isar_best.pt"))
    torch.save(last_state, os.path.join(run_dir, "enc_isar_last.pt"))
    torch.save(lpt.state_dict(), os.path.join(run_dir, "lpt.pt"))
    torch.save(p_i_dict, os.path.join(run_dir, "isar_train_prototypes.pt"))
    torch.save(eval_cache, os.path.join(run_dir, "eval_cache.pt"))

    # Save eval episodes metadata (for reproducibility)
    eval_ep_meta = []
    for ep in eval_cache["episodes"]:
        eval_ep_meta.append({"episode_id": ep["episode_id"],
                              "class_ids": ep["class_ids"],
                              "support_ids": ep["support_sample_ids"],
                              "query_ids": ep["query_sample_ids"]})
    with open(os.path.join(run_dir, "eval_episodes.json"), "w") as f:
        json.dump(eval_ep_meta, f)

    metrics = {
        "ratio": ratio, "k_shot": k_shot, "seed": seed, "pool_size": pool_size,
        "alpha": alpha, "best_val": best_va, "train_time_s": time.time()-t0,
        "ISAR-only": {"mean_acc": float(np.mean(accs_iso)), "std_acc": float(np.std(accs_iso))},
        "RAGA-PB": {"mean_acc": float(np.mean(accs_pb)), "std_acc": float(np.std(accs_pb)),
                    "corrected": corr, "broken": brok, "net_gain": corr-brok},
        "Eval-Shuffle": {"mean_acc": r_shuf["mean_acc"], "std_acc": r_shuf["std_acc"]},
        "run_dir": run_dir,
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"    ISO={metrics['ISAR-only']['mean_acc']:.2%} "
          f"PB={metrics['RAGA-PB']['mean_acc']:.2%} "
          f"(Δ={metrics['RAGA-PB']['mean_acc']-metrics['ISAR-only']['mean_acc']:+.2%}) "
          f"Shuf={r_shuf['mean_acc']:.2%}")
    print(f"    Saved to {run_dir}")

    return metrics


# ============================================================
def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--ratios", type=str, default="0.05")
    p.add_argument("--shots", type=str, default="1")
    p.add_argument("--seeds", type=str, default="0")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--run-tag", type=str, default="")
    args = p.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ratios = [float(r) for r in args.ratios.split(",")]
    shots = [int(s) for s in args.shots.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    tag = args.run_tag or datetime.now().strftime("%Y%m%d_%H%M")
    print(f"RAGA-PB Unified: ratios={ratios} shots={shots} seeds={seeds} dev={dev} tag={tag}")

    hspb = HRRPSourcePrototypeBank()
    hspb.load(os.path.join(PROJ, "reports/raga/experiments/stage3", "hspb_pb.pt"))
    classes_all = hspb.class_names
    p_h_dict = {c: hspb.prototypes[c] for c in classes_all}

    ii = pd.read_parquet(ISAR_IDX); ii = ii[ii["graph_valid"]]
    isar_cache = preload_graphs(ii, ISAR_GD)
    print(f"ISAR: {len(isar_cache)} graphs, HSPB: {len(classes_all)} classes")

    all_metrics = []
    for ratio in ratios:
        for ks in shots:
            for seed in seeds:
                exp_id = f"r{ratio:.0%}_s{ks}_seed{seed}_{tag}".replace("%","pct")
                run_dir = os.path.join(RUNS_DIR, exp_id)
                os.makedirs(run_dir, exist_ok=True)
                print(f"\n{'='*50}\n{exp_id}\n{'='*50}")
                m = run_experiment(ratio, ks, seed, dev, run_dir, isar_cache, ii, hspb, classes_all, p_h_dict)
                all_metrics.append(m)

    # Summary
    print(f"\n{'='*60}\nSUMMARY\n{'='*60}")
    for m in all_metrics:
        iso = m["ISAR-only"]["mean_acc"]; pb = m["RAGA-PB"]["mean_acc"]
        print(f"  r={m['ratio']:.0%} s={m['k_shot']} seed={m['seed']}: ISO={iso:.2%} PB={pb:.2%} Δ={pb-iso:+.2%}")


if __name__ == "__main__":
    main()
