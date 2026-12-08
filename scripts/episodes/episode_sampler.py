#!/usr/bin/env python3
"""
Episode sampler for RAGA-PB few-shot training.

三种协议:
  random:        support/query 来自同一 hard_split
  phi_holdout:   support=phi_train / query=phi_test (跨 hard_split)
  class_disjoint: support/query 来自 train_class

核心: 预构建 numpy 索引数组，采样时仅整数索引操作。
"""

import argparse, os, sys, time
import numpy as np, pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INDEX_PATH = os.path.join(PROJ, "data", "processed", "raga", "graphs", "hrrp_graph_index.parquet")
REPORT_DIR = os.path.join(PROJ, "reports", "raga")

# ======== 池构建工具 ========

def build_pool(df, hard_split, allowed_indices=None):
    """从 DataFrame 构建 numpy 索引池。返回 (indices, class_names, phis, classes, class_to_pos)。

    allowed_indices: 可选 set of int, 进一步限制池的整数位置。用于低资源实验。
    """
    mask = df["graph_valid"].values & (df["hard_split"].values == hard_split)
    if allowed_indices is not None:
        allowed_mask = np.zeros(len(df), dtype=bool)
        allowed_mask[list(allowed_indices)] = True
        mask = mask & allowed_mask
    idx = np.where(mask)[0]
    cnames = df["class_name"].values[idx]
    phis = df["phi"].values[idx].astype(np.int32)
    classes = sorted(set(cnames))
    class_to_pos = {c: np.where(cnames == c)[0] for c in classes}
    return idx, cnames, phis, classes, class_to_pos


class EpisodeSampler:
    """numpy 预索引型 episode sampler。"""

    def __init__(self, df, protocol="random", seed=42,
                 support_split="train", query_split=None,
                 phi_train=(0, 42), phi_test=(48, 60),
                 allowed_train_indices=None):
        self.protocol = protocol
        self.rng = np.random.RandomState(seed)
        self.phi_train = phi_train
        self.phi_test = phi_test
        self.allowed_train_indices = allowed_train_indices

        # Support 池
        si, sc, sp, sclasses, sc2p = build_pool(df, support_split, allowed_train_indices)
        self.s_idx = si
        self.s_class = sc
        self.s_phi = sp
        self.s_classes = sclasses
        self.s_c2p = sc2p

        # Query 池 (默认 = support 池)
        if query_split and query_split != support_split:
            qi, qc, qp, qclasses, qc2p = build_pool(df, query_split)
        else:
            qi, qc, qp, qclasses, qc2p = si, sc, sp, sclasses, sc2p
        self.q_idx = qi
        self.q_class = qc
        self.q_phi = qp
        self.q_classes = qclasses
        self.q_c2p = qc2p

        # 类分离 (基于全量 df 的 class_split)
        self.train_classes = sorted(
            df[df["class_split"] == "train_class"]["class_name"].unique()
        )
        self.test_classes = sorted(
            df[df["class_split"] == "test_class"]["class_name"].unique()
        )

    @property
    def train_pool_size(self):
        """训练池中图的数量"""
        return len(self.s_idx)

    @property
    def train_pool_classes(self):
        """训练池中的类数"""
        return len(self.s_classes)

    @property
    def train_pool_phi_range(self):
        """训练池中 phi 的范围"""
        if len(self.s_phi) == 0:
            return (0, 0)
        return (int(self.s_phi.min()), int(self.s_phi.max()))

    def get_pool_stats(self):
        """返回训练池统计信息"""
        from collections import Counter
        class_counts = Counter(self.s_class)
        return {
            "n_graphs": len(self.s_idx),
            "n_classes": len(self.s_classes),
            "class_counts": dict(class_counts),
            "phi_min": int(self.s_phi.min()) if len(self.s_phi) > 0 else 0,
            "phi_max": int(self.s_phi.max()) if len(self.s_phi) > 0 else 0,
            "theta_unique": len(set(
                self.s_idx  # placeholder, actual theta from df
            )),
        }

    def _pick(self, positions, n, allow_repeat=False):
        if len(positions) == 0:
            return np.array([], dtype=np.int64)
        if allow_repeat or n > len(positions):
            return self.rng.choice(positions, size=n, replace=True)
        return self.rng.choice(positions, size=n, replace=False)

    def sample(self, n_way=5, k_shot=1, q_query=15):
        meta = {"protocol": self.protocol, "n_way": n_way,
                "k_shot": k_shot, "q_query": q_query}
        if self.protocol == "random":
            return self._sample_random(n_way, k_shot, q_query, meta)
        elif self.protocol == "phi_holdout":
            return self._sample_phi_holdout(n_way, k_shot, q_query, meta)
        elif self.protocol == "class_disjoint":
            return self._sample_class_disjoint(n_way, k_shot, q_query, meta)
        raise ValueError(self.protocol)

    def _choose_classes(self, n_way, from_list):
        n = min(n_way, len(from_list))
        idx = self.rng.choice(len(from_list), size=n, replace=False)
        return [from_list[i] for i in idx]

    def _sample_random(self, n_way, k_shot, q_query, meta):
        classes = self._choose_classes(n_way, self.s_classes)
        meta["classes"] = classes
        s_parts, q_parts = [], []
        for c in classes:
            pos = self.s_c2p.get(c, np.array([], dtype=np.int64))
            p = self._pick(pos, k_shot + q_query, allow_repeat=len(pos) < k_shot + q_query)
            s_parts.append(p[:k_shot])
            q_parts.append(p[k_shot:])
        sp = np.concatenate(s_parts) if s_parts else np.array([], dtype=np.int64)
        qp = np.concatenate(q_parts) if q_parts else np.array([], dtype=np.int64)
        return self.s_idx[sp], self.s_idx[qp], meta

    def _sample_phi_holdout(self, n_way, k_shot, q_query, meta):
        # 只使用同时在 support 和 query 池中都存在的类
        common = sorted(set(self.s_classes) & set(self.q_classes))
        classes = self._choose_classes(n_way, common)
        meta["classes"] = classes

        s_parts, q_parts = [], []
        for c in classes:
            # support: s_pool 中 phi ∈ phi_train
            spos = self.s_c2p.get(c, np.array([], dtype=np.int64))
            sphi = self.s_phi[spos]
            s_valid = spos[(sphi >= self.phi_train[0]) & (sphi <= self.phi_train[1])]
            s_parts.append(self._pick(s_valid, k_shot, allow_repeat=len(s_valid) < k_shot))

            # query: q_pool 中 phi ∈ phi_test
            qpos = self.q_c2p.get(c, np.array([], dtype=np.int64))
            qphi = self.q_phi[qpos]
            q_valid = qpos[(qphi >= self.phi_test[0]) & (qphi <= self.phi_test[1])]
            q_parts.append(self._pick(q_valid, q_query, allow_repeat=len(q_valid) < q_query))

        sp = np.concatenate(s_parts)
        qp = np.concatenate(q_parts)
        return self.s_idx[sp], self.q_idx[qp], meta

    def _sample_class_disjoint(self, n_way, k_shot, q_query, meta):
        # 从 train_classes 中选
        usable = [c for c in self.train_classes if c in self.s_classes]
        if len(usable) < n_way:
            usable = [c for c in self.s_classes if c in self.train_classes]  # fallback
        classes = self._choose_classes(n_way, usable)
        meta["classes"] = classes

        s_parts, q_parts = [], []
        for c in classes:
            pos = self.s_c2p.get(c, np.array([], dtype=np.int64))
            p = self._pick(pos, k_shot + q_query, allow_repeat=len(pos) < k_shot + q_query)
            s_parts.append(p[:k_shot])
            q_parts.append(p[k_shot:])
        sp = np.concatenate(s_parts) if s_parts else np.array([], dtype=np.int64)
        qp = np.concatenate(q_parts) if q_parts else np.array([], dtype=np.int64)
        return self.s_idx[sp], self.s_idx[qp], meta


# ======== 验证 ========

def validate_one(name, sampler, df, n_way, k_shot, q_query, n_eps):
    errors = []
    gaps = []
    t0 = time.time()
    for i in range(n_eps):
        s_df_idx, q_df_idx, meta = sampler.sample(n_way, k_shot, q_query)
        if len(s_df_idx) != n_way * k_shot:
            errors.append(f"ep{i}: |s|={len(s_df_idx)}")
        if len(q_df_idx) != n_way * q_query:
            errors.append(f"ep{i}: |q|={len(q_df_idx)}")
        if set(s_df_idx) & set(q_df_idx):
            errors.append(f"ep{i}: overlap")

        # 用原始 df 取值
        s_phi = df.loc[s_df_idx, "phi"].values.astype(float)
        q_phi = df.loc[q_df_idx, "phi"].values.astype(float)
        if len(s_phi) and len(q_phi):
            gaps.append(abs(s_phi.mean() - q_phi.mean()))

        if name == "phi_holdout":
            if (s_phi < 0).any() or (s_phi > 42).any():
                errors.append(f"ep{i}: s phi out of [0,42]: {s_phi.min():.0f}-{s_phi.max():.0f}")
            if (q_phi < 48).any() or (q_phi > 60).any():
                errors.append(f"ep{i}: q phi out of [48,60]: {q_phi.min():.0f}-{q_phi.max():.0f}")

        if i < 3 and not errors:
            print(f"  ep{i}: cls={meta['classes']} "
                  f"sφ=[{s_phi.min():.0f},{s_phi.max():.0f}] "
                  f"qφ=[{q_phi.min():.0f},{q_phi.max():.0f}] gap={gaps[-1]:.1f}")

    t = time.time() - t0
    gaps = np.array(gaps) if gaps else np.array([0])
    return errors, gaps, t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-episodes", type=int, default=500)
    p.add_argument("--n-way", type=int, default=5)
    p.add_argument("--k-shot", type=int, default=1)
    p.add_argument("--q-query", type=int, default=15)
    args = p.parse_args()

    print("加载索引...")
    df = pd.read_parquet(INDEX_PATH)
    for s in ["train", "val", "test", "unused"]:
        print(f"  {s}: {(df['hard_split']==s).sum()}")

    os.makedirs(REPORT_DIR, exist_ok=True)

    configs = [
        ("random",         EpisodeSampler(df, "random",         support_split="train", seed=42)),
        ("phi_holdout",    EpisodeSampler(df, "phi_holdout",    support_split="train", query_split="unused", seed=42)),
        ("class_disjoint", EpisodeSampler(df, "class_disjoint", support_split="train", seed=42)),
    ]

    all_errs, all_gaps = {}, {}
    for name, sampler in configs:
        print(f"\n{'='*50}\n{name}\n{'='*50}")
        errs, gaps, t = validate_one(name, sampler, df, args.n_way, args.k_shot,
                                     args.q_query, args.n_episodes)
        all_errs[name] = errs
        all_gaps[name] = gaps
        print(f"  time={t:.1f}s ({t/args.n_episodes*1000:.1f}ms/ep)")
        print(f"  errors={len(errs)} φ_gap: min={gaps.min():.1f} max={gaps.max():.1f} "
              f"mean={gaps.mean():.1f} med={np.median(gaps):.1f}")

    # 报告
    report = os.path.join(REPORT_DIR, "episode_sampler_report.md")
    with open(report, "w") as f:
        f.write(f"# Episode Sampler 验证报告\n\n"
                f"- N-way={args.n_way} K-shot={args.k_shot} Q={args.q_query}\n"
                f"- Episodes/protocol={args.n_episodes}\n\n")
        for name, _ in configs:
            e, g = all_errs[name], all_gaps[name]
            f.write(f"## {name}\n\n- Errors: {len(e)}\n"
                    f"- φ gap: min={g.min():.1f} max={g.max():.1f} "
                    f"mean={g.mean():.1f} med={np.median(g):.1f}\n\n")
        total = sum(len(v) for v in all_errs.values())
        f.write(f"## 结论\n{'PASS' if total == 0 else f'{total} errors'}\n")

    total = sum(len(v) for v in all_errs.values())
    print(f"\n{'PASS' if total == 0 else 'FAIL'} — report: {report}")
    if total:
        sys.exit(1)


if __name__ == "__main__":
    _t0 = time.time()
    main()
    print(f"Total: {time.time()-_t0:.1f}s")
