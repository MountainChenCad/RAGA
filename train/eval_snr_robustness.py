#!/usr/bin/env python3
"""SNR robustness: ISAR JPEG 加高斯白噪声 → 重新提取散射图 → 评估."""
import os, sys, json, glob, math, time
import numpy as np, pandas as pd
import torch, torch.nn.functional as F
from torch_geometric.loader import DataLoader as PygLoader
from PIL import Image
from scipy import ndimage
from scipy.spatial.distance import pdist, squareform

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ); sys.path.insert(0, os.path.join(PROJ, "scripts"))
from models.raga.gine_encoder import GINEEncoder
from models.raga.raga_pb import HRRPSourcePrototypeBank
from episodes.episode_sampler import EpisodeSampler

ISAR_JPEG_BASE = os.path.join(PROJ, "data", "simulated", "isar")
ISAR_IDX = os.path.join(PROJ, "data/processed/raga/graphs/isar_graph_index.parquet")
NORM_PATH = os.path.join(PROJ, "data/processed/raga/normalizers/isar_graph_normalizer.json")
HSPB_PATH = os.path.join(PROJ, "reports/raga/experiments/stage3/hspb_pb.pt")
RUNS_DIR = os.path.join(PROJ, "outputs/raga_pb/runs")
TABLES_DIR = os.path.join(PROJ, "reports/raga/tables")
os.makedirs(TABLES_DIR, exist_ok=True)

N_WAY, Q_QUERY = 5, 10; TEST_EPS = 100
SNR_LEVELS = [0, 5, 10, 15, 20]  # dB


class LinearLPT(torch.nn.Module):
    def __init__(self, dim=128): super().__init__(); self.W = torch.nn.Linear(dim, dim, bias=False)
    def forward(self, x): return F.normalize(self.W(x), dim=-1)


# ---- ISAR graph extraction (从 build_isar_graphs.py 提取) ----

def load_image(fp):
    img = Image.open(fp).convert("L")
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr, img.size


def add_gaussian_noise(arr, snr_db, rng):
    """给图像加高斯白噪声, SNR in dB. signal_power = var(arr), noise ~ N(0, sigma^2)."""
    sig_pow = arr.var()
    if sig_pow < 1e-10: sig_pow = 1e-10
    sigma = math.sqrt(sig_pow / (10 ** (snr_db / 10.0)))
    noise = rng.normal(0, sigma, arr.shape).astype(np.float32)
    noisy = np.clip(arr + noise, 0.0, 1.0)
    return noisy


def rgb_to_logamp_from_arr(arr):
    M = np.log1p(arr * 10.0)
    med, mad = np.median(M), np.median(np.abs(M - np.median(M))) + 1e-8
    return (M - med) / mad, arr


def detect_centers(M, lam=3.0, min_area=3, max_k=60):
    mad = np.median(np.abs(M - np.median(M))) + 1e-8
    th = np.median(M) + lam * mad
    bw = M > th
    bw = ndimage.binary_opening(bw, np.ones((2, 2)))
    bw = ndimage.binary_closing(bw, np.ones((2, 2)))
    lab, n = ndimage.label(bw)
    comps = []
    for lbl in range(1, n + 1):
        m = lab == lbl
        if m.sum() < min_area: continue
        ys, xs = np.where(m); vals = M[m]; te = vals.sum()
        cx = (xs * vals).sum() / (te + 1e-8); cy = (ys * vals).sum() / (te + 1e-8)
        comps.append({"area": int(m.sum()), "cx": cx, "cy": cy, "peak": vals.max(), "energy": te})
    comps.sort(key=lambda c: c["energy"], reverse=True); comps = comps[:max_k]
    if not comps:
        H, W = M.shape; flat = M.ravel()
        top = np.argpartition(flat, -10)[-10:]
        for idx in top:
            y, x = divmod(idx, W)
            comps.append({"area": 1, "cx": x, "cy": y, "peak": flat[idx], "energy": flat[idx]})
        comps.sort(key=lambda c: c["energy"], reverse=True); comps = comps[:max_k]
    return comps


def tokens_from_comps(comps, M, shape):
    H, W = shape; total_e = M.sum() + 1e-8; tokens = []
    for c in comps:
        x = c["cx"] / (W - 1) * 2 - 1; y = c["cy"] / (H - 1) * 2 - 1
        amp = np.log1p(c["energy"]); scale = np.sqrt(c["area"] / np.pi)
        er = c["energy"] / total_e; lc = c["peak"] - np.median(M)
        tokens.append([x, y, amp, scale, er, lc, 0.0])
    if not tokens: return np.zeros((0, 7), dtype=np.float32)
    t = np.array(tokens, dtype=np.float32)
    order = np.argsort(t[:, 2])[::-1]
    for i, idx in enumerate(order): t[idx, 6] = 1.0 - i / max(len(t) - 1, 1)
    return t


def build_graph(tokens):
    N = len(tokens)
    if N == 0: return None
    gn = tokens.mean(axis=0, keepdims=True)
    x_np = np.concatenate([tokens, gn], axis=0); gid = N
    edges = {}; [edges.setdefault((i, i), 0) for i in range(N + 1)]
    k = min(6, N - 1)
    if N > 1:
        coords = x_np[:N, :2]
        for i in range(N):
            d = np.sum((coords - coords[i]) ** 2, axis=1); d[i] = np.inf
            for j in np.argpartition(d, k)[:k]:
                u, v = i, int(j)
                edges[(u, v)] = _resolve(edges.get((u, v)), 1)
    if N > 2:
        coords = x_np[:N, :2]; dm = squareform(pdist(coords))
        in_tree = {0}
        while len(in_tree) < N:
            best = (np.inf, -1, -1)
            for u in in_tree:
                for v in range(N):
                    if v not in in_tree and dm[u, v] < best[0]: best = (dm[u, v], u, v)
            in_tree.add(best[1]); in_tree.add(best[2])
            edges[(best[1], best[2])] = _resolve(edges.get((best[1], best[2])), 2)
            edges[(best[2], best[1])] = _resolve(edges.get((best[2], best[1])), 2)
    for i in range(N):
        edges[(gid, i)] = _resolve(edges.get((gid, i)), 3)
        edges[(i, gid)] = _resolve(edges.get((i, gid)), 3)
    el = sorted(edges.keys())
    ei = np.array([[u for u, _ in el], [v for _, v in el]], dtype=np.int64)
    et = np.array([edges[k] for k in el], dtype=np.int64)
    ea = np.zeros((len(el), 8), dtype=np.float32)
    for ei_, (u, v) in enumerate(el):
        xu, xv = x_np[u], x_np[v]; dx, dy = float(xv[0] - xu[0]), float(xv[1] - xu[1])
        dist = math.sqrt(dx**2 + dy**2)
        ea[ei_, 0] = dx; ea[ei_, 1] = dy; ea[ei_, 2] = dist
        ea[ei_, 3] = math.exp(-dist / 0.1)
        ea[ei_, 4] = float(xv[2] - xu[2])
        ea[ei_, 5] = math.log(max(abs(xv[2]), 1e-8) / max(abs(xu[2]), 1e-8))
        ea[ei_, 6] = float(xv[3] - xu[3]); ea[ei_, 7] = float(et[ei_])
    if np.any(~np.isfinite(x_np)) or np.any(~np.isfinite(ea)): return None
    from torch_geometric.data import Data
    return Data(x=torch.from_numpy(x_np).float(), edge_index=torch.from_numpy(ei).long(),
                edge_attr=torch.from_numpy(ea).float(), edge_type=torch.from_numpy(et).long(),
                num_valid_centers=N, global_node_idx=gid)


def _resolve(old, new):
    prio = {0: 0, 3: 1, 2: 2, 1: 3}
    return old if prio.get(old, 9) <= prio.get(new, 9) else new


def apply_norm_to_graph(g, norm):
    """应用已有的 normalizer."""
    import copy
    g = copy.deepcopy(g)
    xm = torch.tensor(norm["node_median"]); xd = torch.tensor(norm["node_mad"]) + 1e-8
    em = torch.tensor(norm["edge_median"]); ed = torch.tensor(norm["edge_mad"]) + 1e-8
    tau = norm["tau"]
    xn = g.x.numpy(); en = g.edge_attr.numpy()
    xn_n = (xn - xm.numpy()) / xd.numpy()
    en_n = en.copy()
    en_n[:, 0] = (en[:, 0] - em[0].item()) / ed[0].item()
    en_n[:, 1] = (en[:, 1] - em[1].item()) / ed[1].item()
    en_n[:, 2] = (en[:, 2] - em[2].item()) / ed[2].item()
    en_n[:, 3] = np.exp(-np.abs(en_n[:, 2]) / max(tau, 0.001))
    en_n[:, 4] = (en[:, 4] - em[4].item()) / ed[4].item()
    en_n[:, 5] = (en[:, 5] - em[5].item()) / ed[5].item()
    en_n[:, 6] = (en[:, 6] - em[6].item()) / ed[6].item()
    en_n[:, 7] = en[:, 7]
    xn_n = np.nan_to_num(xn_n, 0).clip(-10, 10).astype(np.float32)
    en_n = np.nan_to_num(en_n, 0).clip(-10, 10).astype(np.float32)
    g.x = torch.from_numpy(xn_n); g.edge_attr = torch.from_numpy(en_n)
    return g


def extract_graph_from_jpeg(fp, snr_db, rng, norm):
    """从 JPEG 文件提取散射图 (可选加噪)."""
    arr, size = load_image(fp)
    if snr_db is not None and snr_db < 999:
        arr = add_gaussian_noise(arr, snr_db, rng)
    M, _ = rgb_to_logamp_from_arr(arr)
    comps = detect_centers(M)
    tokens = tokens_from_comps(comps, M, size)
    g = build_graph(tokens)
    if g is None:
        return None
    return apply_norm_to_graph(g, norm)


def get_jpeg_path(row):
    split = "train" if row["class_split"] == "train_class" else "test"
    fname = f"{row['class_name']}_isar_theta_{int(row['theta'])}_phi_{int(row['phi'])}.jpg"
    return os.path.join(ISAR_JPEG_BASE, split, row["class_name"], fname)


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--snrs", type=str, default="")
    args = p.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",")]
    snr_list = [int(x) for x in args.snrs.split(",")] if args.snrs else SNR_LEVELS
    alpha = 0.15
    print(f"SNR Robustness: seeds={seeds} SNRs={snr_list} dev={dev}")

    # Load normalizer
    with open(NORM_PATH) as f: norm = json.load(f)
    print(f"Normalizer: tau={norm['tau']:.4f}")

    # Load HSPB
    hspb = HRRPSourcePrototypeBank(); hspb.load(HSPB_PATH)
    p_h_dict = {c: hspb.prototypes[c] for c in hspb.class_names}

    # Load ISAR index
    ii = pd.read_parquet(ISAR_IDX); ii = ii[ii["graph_valid"]]

    all_results = []

    for seed in seeds:
        print(f"\n=== Seed {seed} ===")
        # Find run dir
        pattern = os.path.join(RUNS_DIR, f"r5pct_s1_seed{seed}_*")
        matches = sorted(glob.glob(pattern))
        if not matches: print(f"  No run dir for seed {seed}"); continue
        run_dir = matches[0]

        # Load encoder + LPT
        enc = GINEEncoder().to(dev)
        enc.load_state_dict(torch.load(os.path.join(run_dir, "enc_isar_best.pt"), map_location=dev, weights_only=False))
        enc.eval()
        lpt = LinearLPT().to(dev)
        lpt.load_state_dict(torch.load(os.path.join(run_dir, "lpt.pt"), map_location=dev, weights_only=False))
        lpt.eval()

        te_samp = EpisodeSampler(ii, "phi_holdout", support_split="train", query_split="unused", seed=seed + 1000)
        rng = np.random.RandomState(seed)

        # Pre-sample episodes (same across SNR levels)
        episodes = [te_samp.sample(N_WAY, 1, Q_QUERY) for _ in range(TEST_EPS)]

        for snr in [None] + snr_list:  # None = clean
            label = "clean" if snr is None else f"snr_{snr}dB"
            print(f"  {label}...", end=" ", flush=True)
            iso_accs = []; sapf_accs = []; shuf_accs = []; skip_count = 0
            rng_shuf = np.random.RandomState(42)
            t0 = time.time()

            for si, qi, _ in episodes:
                # Extract noisy graphs for support + query
                sg = []
                for idx in si:
                    row = ii.loc[idx]; fp = get_jpeg_path(row)
                    g = extract_graph_from_jpeg(fp, snr, rng, norm)
                    if g is not None: sg.append(g.to(dev))
                qg = []
                for idx in qi:
                    row = ii.loc[idx]; fp = get_jpeg_path(row)
                    g = extract_graph_from_jpeg(fp, snr, rng, norm)
                    if g is not None: qg.append(g.to(dev))
                if len(sg) < N_WAY or len(qg) < Q_QUERY: skip_count += 1; continue

                sc = [ii.loc[i, "class_name"] for i in si]; chosen = sorted(set(sc))
                cm = {c: i for i, c in enumerate(chosen)}
                sl = torch.tensor([cm[c] for c in sc], dtype=torch.long).to(dev)
                qc = [ii.loc[i, "class_name"] for i in qi]
                ql = torch.tensor([cm[c] for c in qc])

                try:
                    b = next(iter(PygLoader(sg + qg, batch_size=len(sg + qg), shuffle=False)))
                    with torch.no_grad():
                        z, _ = enc(b)
                        z_s = F.normalize(z[:len(sg)], dim=-1)
                        z_q = F.normalize(z[len(sg):], dim=-1)
                except Exception: skip_count += 1; continue

                nw = len(chosen)
                p_support = torch.zeros(nw, 128, device=dev)
                for k in range(nw):
                    mask = sl == k
                    p_support[k] = F.normalize(z_s[mask].mean(dim=0, keepdim=True), dim=-1) if mask.sum() > 0 else z_s[k]

                p_prior = torch.zeros(nw, 128, device=dev)
                for k, cls in enumerate(chosen):
                    p_prior[k] = F.normalize(lpt(p_h_dict[cls].unsqueeze(0).to(dev)).squeeze(0), dim=-1) if cls in p_h_dict else p_support[k]

                # ISO
                logits_iso = torch.mm(z_q, p_support.T)
                iso_accs.append((logits_iso.argmax(-1).cpu() == ql).float().mean().item())
                # SAPF
                fused = torch.stack([F.normalize((1 - alpha) * p_support[k] + alpha * p_prior[k], dim=-1) for k in range(nw)])
                logits_pb = torch.mm(z_q, fused.T)
                sapf_accs.append((logits_pb.argmax(-1).cpu() == ql).float().mean().item())
                # Label-shuffle
                perm = list(range(nw)); rng_shuf.shuffle(perm); p_prior_shuf = p_prior[perm]
                fused_shuf = torch.stack([F.normalize((1 - alpha) * p_support[k] + alpha * p_prior_shuf[k], dim=-1) for k in range(nw)])
                logits_shuf = torch.mm(z_q, fused_shuf.T)
                shuf_accs.append((logits_shuf.argmax(-1).cpu() == ql).float().mean().item())

            valid_eps = len(iso_accs)
            iso_m = np.mean(iso_accs) if iso_accs else 0
            sapf_m = np.mean(sapf_accs) if sapf_accs else 0
            shuf_m = np.mean(shuf_accs) if shuf_accs else 0
            print(f"ISO={iso_m:.2%} SAPF={sapf_m:.2%} Shuf={shuf_m:.2%} gap={sapf_m-iso_m:+.2%} (skipped={skip_count}, {time.time()-t0:.0f}s)")
            all_results.append({
                "seed": seed, "snr": snr if snr is not None else "clean",
                "iso_acc": iso_m, "sapf_acc": sapf_m,
                "shuf_acc": shuf_m, "gap": sapf_m - iso_m,
                "delta_vs_clean_iso": iso_m,
                "delta_vs_clean_sapf": sapf_m,
                "valid_episodes": valid_eps, "skipped": skip_count,
            })

    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(TABLES_DIR, "snr_robustness_per_seed.csv"), index=False)

    # Summary table
    print(f"\n=== SNR ROBUSTNESS SUMMARY ===")
    summary = []
    for snr in sorted(df["snr"].unique(), key=lambda x: (0 if x == "clean" else int(str(x).replace("snr_","").replace("dB","")))):
        sub = df[df["snr"] == snr]
        iso_m = sub["iso_acc"].mean(); iso_s = sub["iso_acc"].std()
        sapf_m = sub["sapf_acc"].mean(); sapf_s = sub["sapf_acc"].std()
        shuf_m = sub["shuf_acc"].mean(); shuf_s = sub["shuf_acc"].std()
        gap = sapf_m - iso_m
        # Relative to clean
        clean_sub = df[df["snr"] == "clean"]
        clean_iso = clean_sub["iso_acc"].mean()
        clean_sapf = clean_sub["sapf_acc"].mean()
        iso_drop = clean_iso - iso_m
        sapf_drop = clean_sapf - sapf_m
        print(f"  {str(snr):8s}: ISO={iso_m:.2%}(-{iso_drop:.2%}) SAPF={sapf_m:.2%}(-{sapf_drop:.2%}) gap={gap:+.2%}")
        summary.append({
            "snr": snr, "iso_acc": iso_m, "iso_std": iso_s,
            "sapf_acc": sapf_m, "sapf_std": sapf_s,
            "shuf_acc": shuf_m, "shuf_std": shuf_s,
            "gap": gap,
            "iso_drop_vs_clean": iso_drop, "sapf_drop_vs_clean": sapf_drop,
            "n_seeds": len(sub), "n_episodes_per_seed": sub["valid_episodes"].mean(),
        })

    df_s = pd.DataFrame(summary)
    df_s.to_csv(os.path.join(TABLES_DIR, "snr_robustness.csv"), index=False)
    print(f"\nSaved: snr_robustness.csv + snr_robustness_per_seed.csv")
    print("Done.")


if __name__ == "__main__":
    main()
