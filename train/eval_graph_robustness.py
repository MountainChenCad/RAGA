#!/usr/bin/env python3
"""Main-paper graph perturbation robustness evaluation without retraining.

用已有的 5% 1-shot ISAR encoder + LPT + HSPB，在扰动后的 ISAR graph 上评估。
"""
import os, sys, copy, json, glob
import numpy as np, pandas as pd
import torch, torch.nn.functional as F
from torch_geometric.loader import DataLoader as PygLoader

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "scripts"))
from models.raga.gine_encoder import GINEEncoder
from models.raga.proto_head import ProtoClassifier
from models.raga.raga_pb import HRRPSourcePrototypeBank
from episodes.episode_sampler import EpisodeSampler

ISAR_GD = os.path.join(PROJ, "data/processed/raga/graphs/isar")
ISAR_IDX = os.path.join(PROJ, "data/processed/raga/graphs/isar_graph_index.parquet")
HSPB_PATH = os.path.join(PROJ, "reports/raga/experiments/stage3/hspb_pb.pt")
RUNS_DIR = os.path.join(PROJ, "outputs/raga_pb/runs")
TABLES_DIR = os.path.join(PROJ, "reports/raga/tables")
os.makedirs(TABLES_DIR, exist_ok=True)

N_WAY, Q_QUERY = 5, 10; TEST_EPS = 100


class LinearLPT(torch.nn.Module):
    def __init__(self, dim=128): super().__init__(); self.W = torch.nn.Linear(dim, dim, bias=False)
    def forward(self, x): return F.normalize(self.W(x), dim=-1)


# ---- Graph Perturbation Functions ----
# 注意: 不修改图结构 (避免 edge_index 越界)，只做 feature/edge masking + noise

def perturb_node_mask(graph, drop_rate, rng, keep_global=True):
    """随机将非 global 节点的 features 置零 (masking, 不删节点)."""
    g = copy.deepcopy(graph)
    n_nodes = g.x.size(0)
    mask = torch.ones(n_nodes, dtype=torch.bool)
    global_idx = 0 if keep_global and n_nodes > 1 else -1
    for i in range(n_nodes):
        if i == global_idx: continue
        if rng.random() < drop_rate:
            mask[i] = False
    if mask.sum() < 3 and keep_global:
        non_global = [i for i in range(n_nodes) if i != global_idx]
        keep_extra = rng.choice(non_global, size=max(0, 3-int(mask.sum())), replace=False)
        for i in keep_extra: mask[i] = True
    g.x[~mask] = 0.0
    return g


def perturb_edge_mask(graph, drop_rate, rng):
    """随机将 edge_attr 置零 (masking, 不删边)."""
    g = copy.deepcopy(graph)
    if g.edge_attr is not None and g.edge_attr.size(0) > 0:
        n_edges = g.edge_attr.size(0)
        mask = torch.ones(n_edges, dtype=torch.bool)
        for i in range(n_edges):
            if rng.random() < drop_rate:
                mask[i] = False
        g.edge_attr[~mask] = 0.0
    return g


def perturb_feature_noise(graph, sigma, rng, keep_global=True):
    """给 node features 加高斯噪声。"""
    g = copy.deepcopy(graph)
    noise = torch.tensor(rng.normal(0, sigma, g.x.shape), dtype=g.x.dtype)
    n_nodes = g.x.size(0)
    mask = torch.ones(n_nodes, dtype=torch.bool)
    if keep_global and n_nodes > 1:
        mask[0] = False
    g.x[mask] = g.x[mask] + noise[mask]
    return g


PERTURBATIONS = {
    "node_mask_30": lambda g, rng: perturb_node_mask(g, 0.30, rng),
    "edge_mask_30": lambda g, rng: perturb_edge_mask(g, 0.30, rng),
    "feature_noise_020": lambda g, rng: perturb_feature_noise(g, 0.20, rng),
}


# ---- Evaluation ----
def evaluate_methods_perturbed(enc_isar, isar_cache, ii, dev, te_samp, lpt, p_h_dict,
                                p_i_dict, alpha, n_eps, k_shot, perturb_fn, rng):
    """评估 ISAR-only, SAPF, label-shuffle 在一个扰动设置下的表现."""
    enc_isar.eval(); lpt.eval()
    accs_iso = []; accs_pb = []; accs_shuf = []
    rng_shuf = np.random.RandomState(42)

    with torch.no_grad():
        for _ in range(n_eps):
            si, qi, _ = te_samp.sample(N_WAY, k_shot, Q_QUERY)
            # Load and perturb support + query graphs
            sg_raw = [isar_cache[i] for i in si]
            qg_raw = [isar_cache[i] for i in qi]
            sg = [perturb_fn(g.cpu(), rng).to(dev) for g in sg_raw]
            qg = [perturb_fn(g.cpu(), rng).to(dev) for g in qg_raw]

            sc = [ii.loc[i, "class_name"] for i in si]; chosen = sorted(set(sc))
            cm = {c: i for i, c in enumerate(chosen)}
            sl = torch.tensor([cm[c] for c in sc], dtype=torch.long).to(dev)
            qc = [ii.loc[i, "class_name"] for i in qi]
            ql = torch.tensor([cm[c] for c in qc])

            try:
                b = next(iter(PygLoader(sg + qg, batch_size=len(sg + qg), shuffle=False)))
            except Exception:
                continue
            z, _ = enc_isar(b)
            z_s = F.normalize(z[:len(sg)], dim=-1); z_q = F.normalize(z[len(sg):], dim=-1)
            nw = len(chosen)

            # ISAR support prototypes
            p_support = torch.zeros(nw, 128, device=dev)
            for k in range(nw):
                mask = sl == k
                if mask.sum() > 0:
                    p_support[k] = F.normalize(z_s[mask].mean(dim=0, keepdim=True), dim=-1)
                else:
                    p_support[k] = z_s[k]

            # Translated HRRP priors
            p_prior = torch.zeros(nw, 128, device=dev)
            for k, cls in enumerate(chosen):
                if cls in p_h_dict:
                    p_prior[k] = F.normalize(lpt(p_h_dict[cls].unsqueeze(0).to(dev)).squeeze(0), dim=-1)
                else:
                    p_prior[k] = p_support[k]

            # ISAR-only
            logits_iso = torch.mm(z_q, p_support.T)
            accs_iso.append((logits_iso.argmax(-1).cpu() == ql).float().mean().item())

            # SAPF
            fused = torch.zeros(nw, 128, device=dev)
            for k in range(nw):
                fused[k] = F.normalize((1 - alpha) * p_support[k] + alpha * p_prior[k], dim=-1)
            logits_pb = torch.mm(z_q, fused.T)
            accs_pb.append((logits_pb.argmax(-1).cpu() == ql).float().mean().item())

            # Label-shuffle SAPF (shuffle prior assignment)
            perm = list(range(nw)); rng_shuf.shuffle(perm)
            p_prior_shuf = p_prior[perm]
            fused_shuf = torch.zeros(nw, 128, device=dev)
            for k in range(nw):
                fused_shuf[k] = F.normalize((1 - alpha) * p_support[k] + alpha * p_prior_shuf[k], dim=-1)
            logits_shuf = torch.mm(z_q, fused_shuf.T)
            accs_shuf.append((logits_shuf.argmax(-1).cpu() == ql).float().mean().item())

    return {
        "iso_mean": float(np.mean(accs_iso)), "iso_std": float(np.std(accs_iso)),
        "sapf_mean": float(np.mean(accs_pb)), "sapf_std": float(np.std(accs_pb)),
        "shuf_mean": float(np.mean(accs_shuf)), "shuf_std": float(np.std(accs_shuf)),
    }


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--ratio", type=float, default=0.05)
    p.add_argument("--shot", type=int, default=1)
    args = p.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",")]
    alpha = 0.3 * 1.0 / (args.shot + 1.0)
    print(f"P2 Graph Perturbation Robustness: ratio={args.ratio} shot={args.shot} alpha={alpha} dev={dev}")

    # Load HSPB
    hspb = HRRPSourcePrototypeBank()
    hspb.load(HSPB_PATH)
    classes_all = hspb.class_names
    p_h_dict = {c: hspb.prototypes[c] for c in classes_all}
    print(f"HSPB: {len(classes_all)} classes")

    # Load ISAR index + graphs
    ii = pd.read_parquet(ISAR_IDX); ii = ii[ii["graph_valid"]]
    isar_cache = {}
    for i, row in ii.iterrows():
        isar_cache[i] = torch.load(os.path.join(ISAR_GD, f"{row['sample_id']}.pt"), weights_only=False)
    print(f"ISAR: {len(isar_cache)} graphs")

    # Find clean 5% 1-shot run dirs
    iso_ratio_str = f"{int(args.ratio*100)}pct" if args.ratio >= 0.01 else "1pct"
    run_seeds = min(len(seeds), 5)  # use up to 5 seeds
    run_dirs = []
    for s in seeds:
        pattern = os.path.join(RUNS_DIR, f"r{iso_ratio_str}_s{args.shot}_seed{s}_*")
        matches = glob.glob(pattern)
        if matches: run_dirs.append(sorted(matches)[0])

    all_results = []

    for seed_idx, (seed, run_dir) in enumerate(zip(seeds, run_dirs)):
        print(f"\n=== Seed {seed} (run_dir={os.path.basename(run_dir)}) ===")

        # Load encoder + LPT
        enc = GINEEncoder().to(dev)
        enc.load_state_dict(torch.load(os.path.join(run_dir, "enc_isar_best.pt"), map_location=dev))
        enc.eval()

        lpt = LinearLPT().to(dev)
        lpt.load_state_dict(torch.load(os.path.join(run_dir, "lpt.pt"), map_location=dev))
        lpt.eval()

        # Load ISAR train prototypes
        p_i_dict = torch.load(os.path.join(run_dir, "isar_train_prototypes.pt"), map_location="cpu")

        # Test sampler
        te_samp = EpisodeSampler(ii, "phi_holdout", support_split="train", query_split="unused",
                                  seed=seed + 1000)

        rng = np.random.RandomState(seed)

        # 1. Clean baseline
        print("  clean...", end=" ", flush=True)
        r_clean = evaluate_methods_perturbed(
            enc, isar_cache, ii, dev, te_samp, lpt, p_h_dict, p_i_dict,
            alpha, TEST_EPS, args.shot, lambda g, rng: g, rng)
        all_results.append({
            "seed": seed, "perturbation": "clean", "level": 0,
            "iso_acc": r_clean["iso_mean"], "iso_std": r_clean["iso_std"],
            "sapf_acc": r_clean["sapf_mean"], "sapf_std": r_clean["sapf_std"],
            "shuf_acc": r_clean["shuf_mean"], "shuf_std": r_clean["shuf_std"],
        })
        print(f"ISO={r_clean['iso_mean']:.2%} SAPF={r_clean['sapf_mean']:.2%}")

        # 2. Perturbed evaluations
        for pname, pfn in PERTURBATIONS.items():
            print(f"  {pname}...", end=" ", flush=True)
            r = evaluate_methods_perturbed(
                enc, isar_cache, ii, dev, te_samp, lpt, p_h_dict, p_i_dict,
                alpha, TEST_EPS, args.shot, pfn, rng)
            # Parse level from name
            level = float(pname.split("_")[-1]) if pname.split("_")[-1].replace(".", "").isdigit() else 0
            all_results.append({
                "seed": seed, "perturbation": pname, "level": level,
                "iso_acc": r["iso_mean"], "iso_std": r["iso_std"],
                "sapf_acc": r["sapf_mean"], "sapf_std": r["sapf_std"],
                "shuf_acc": r["shuf_mean"], "shuf_std": r["shuf_std"],
            })
            print(f"ISO={r['iso_mean']:.2%} SAPF={r['sapf_mean']:.2%}")

    # Aggregate across seeds
    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(TABLES_DIR, "noise_graph_robustness_per_seed.csv"), index=False)

    # Summary table
    summary_rows = []
    for pert in df["perturbation"].unique():
        sub = df[df["perturbation"] == pert]
        if len(sub) == 0: continue
        iso_mean = sub["iso_acc"].mean(); iso_std = sub["iso_acc"].std()
        sapf_mean = sub["sapf_acc"].mean(); sapf_std = sub["sapf_acc"].std()
        shuf_mean = sub["shuf_acc"].mean(); shuf_std = sub["shuf_acc"].std()
        # relative to this pert's clean (use the same seeds' clean)
        clean_seeds = df[(df["perturbation"] == "clean") & (df["seed"].isin(sub["seed"].unique()))]
        clean_iso = clean_seeds["iso_acc"].mean() if len(clean_seeds) else iso_mean
        clean_sapf = clean_seeds["sapf_acc"].mean() if len(clean_seeds) else sapf_mean
        summary_rows.append({
            "perturbation": pert,
            "level": sub["level"].iloc[0],
            "iso_acc": iso_mean, "iso_std": iso_std,
            "sapf_acc": sapf_mean, "sapf_std": sapf_std,
            "shuf_acc": shuf_mean, "shuf_std": shuf_std,
            "iso_drop": clean_iso - iso_mean,
            "sapf_drop": clean_sapf - sapf_mean,
            "gap_iso_vs_sapf": sapf_mean - iso_mean,
            "gap_sapf_vs_shuf": sapf_mean - shuf_mean,
            "n_seeds": len(sub),
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(TABLES_DIR, "noise_graph_robustness.csv"), index=False)

    print(f"\n=== ROBUSTNESS SUMMARY ===")
    for _, row in df_summary.iterrows():
        print(f"{row['perturbation']:25s} ISO={row['iso_acc']:.2%}(-{row['iso_drop']:.2%}) "
              f"SAPF={row['sapf_acc']:.2%}(-{row['sapf_drop']:.2%}) "
              f"gap={row['gap_iso_vs_sapf']:+.2%} "
              f"shuf_gap={row['gap_sapf_vs_shuf']:+.2%}")

    print("\nDone.")


if __name__ == "__main__":
    main()
