#!/usr/bin/env python3
"""B0.5: 预采样共享 episode 文件。所有 B1 方法必须读取同一批 episodes。"""
import argparse
from pathlib import Path
import random
import numpy as np
import pandas as pd

CLASS_NAMES = ["EP-3E", "F18", "F22", "F35", "IDF", "QQY"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASS_NAMES)}


def load_image_index(path):
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    df = df[df["class_name"].isin(CLASS_NAMES)].copy()
    df["class_id"] = df["class_name"].map(CLASS_TO_ID)
    return df


def split_phi(df):
    train = df[(df["phi"] >= 0) & (df["phi"] <= 42)].copy()
    query = df[(df["phi"] >= 48) & (df["phi"] <= 60)].copy()
    return train, query


def make_low_resource_subset(train_df, ratio, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for cls, g in train_df.groupby("class_name"):
        g = g.sort_values("sample_id")
        k = max(1, int(round(len(g) * ratio)))
        idx = rng.choice(g.index.to_numpy(), size=k, replace=False)
        parts.append(train_df.loc[idx])
    return pd.concat(parts, ignore_index=True)


def sample_episodes(support_pool, query_pool, ratio_name, ratio, shot, seed,
                    n_way=5, q_per_class=10, n_episodes=100):
    rng = random.Random(seed)
    common_classes = sorted(set(support_pool["class_name"]) & set(query_pool["class_name"]))

    if len(common_classes) < n_way:
        raise ValueError(f"Need {n_way} classes, got {len(common_classes)}")

    rows = []
    for ep_id in range(n_episodes):
        ep_classes = rng.sample(common_classes, n_way)

        for local_id, cls in enumerate(ep_classes):
            sg = support_pool[support_pool["class_name"] == cls]
            qg = query_pool[query_pool["class_name"] == cls]

            if len(sg) < shot:
                raise ValueError(f"Episode {ep_id}, {cls}: support pool {len(sg)} < shot {shot}")
            if len(qg) < q_per_class:
                raise ValueError(f"Episode {ep_id}, {cls}: query pool {len(qg)} < q_per_class")

            support_sample = sg.sample(n=shot, replace=False,
                                       random_state=rng.randint(0, 10**9))
            query_sample = qg.sample(n=q_per_class, replace=False,
                                     random_state=rng.randint(0, 10**9))

            for k, (_, r) in enumerate(support_sample.iterrows()):
                rows.append({
                    "episode_id": ep_id,
                    "role": "support",
                    "class_name": cls,
                    "class_id": CLASS_TO_ID[cls],
                    "episode_class_id": local_id,
                    "sample_id": str(r["sample_id"]),
                    "image_path": r["image_path"],
                    "phi": float(r["phi"]),
                    "theta": float(r["theta"]) if "theta" in r and pd.notna(r["theta"]) else float("nan"),
                    "shot_index": int(k),
                    "ratio": ratio_name,
                    "ratio_value": ratio,
                    "shot": shot,
                    "seed": seed,
                })

            for k, (_, r) in enumerate(query_sample.iterrows()):
                rows.append({
                    "episode_id": ep_id,
                    "role": "query",
                    "class_name": cls,
                    "class_id": CLASS_TO_ID[cls],
                    "episode_class_id": local_id,
                    "sample_id": str(r["sample_id"]),
                    "image_path": r["image_path"],
                    "phi": float(r["phi"]),
                    "theta": float(r["theta"]) if "theta" in r and pd.notna(r["theta"]) else float("nan"),
                    "shot_index": int(k),
                    "ratio": ratio_name,
                    "ratio_value": ratio,
                    "shot": shot,
                    "seed": seed,
                })

    return pd.DataFrame(rows)


def audit_episode_df(ep_df, n_way, shot, q_per_class, n_episodes):
    errors = []
    for ep_id, g in ep_df.groupby("episode_id"):
        support = g[g["role"] == "support"]
        query = g[g["role"] == "query"]
        if support["class_name"].nunique() != n_way:
            errors.append(f"ep {ep_id}: support classes {support['class_name'].nunique()}")
        if query["class_name"].nunique() != n_way:
            errors.append(f"ep {ep_id}: query classes {query['class_name'].nunique()}")
        if len(support) != n_way * shot:
            errors.append(f"ep {ep_id}: support rows {len(support)} != {n_way * shot}")
        if len(query) != n_way * q_per_class:
            errors.append(f"ep {ep_id}: query rows {len(query)} != {n_way * q_per_class}")
        inter = set(support["sample_id"]) & set(query["sample_id"])
        if inter:
            errors.append(f"ep {ep_id}: support/query overlap {len(inter)}")
        for cls in support["class_name"].unique():
            sn = len(support[support["class_name"] == cls])
            qn = len(query[query["class_name"] == cls])
            if sn != shot:
                errors.append(f"ep {ep_id}, {cls}: support count {sn} != {shot}")
            if qn != q_per_class:
                errors.append(f"ep {ep_id}, {cls}: query count {qn} != {q_per_class}")
    if ep_df["episode_id"].nunique() != n_episodes:
        errors.append(f"episode count {ep_df['episode_id'].nunique()} != {n_episodes}")
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out_dir", default="outputs/raga_image_baselines_v1/episodes")
    ap.add_argument("--ratios", nargs="+", default=["0.01:1pct", "0.05:5pct"])
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 5])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--n_episodes", type=int, default=100)
    ap.add_argument("--n_way", type=int, default=5)
    ap.add_argument("--q_per_class", type=int, default=10)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_image_index(args.index)
    train, query = split_phi(df)

    audit_lines = []
    audit_lines.append("# Image Baseline Episode Audit\n")
    audit_lines.append(f"Train pool: {len(train)} ({len(train)//6}/class)")
    audit_lines.append(f"Query pool: {len(query)} ({len(query)//6}/class)")

    for ratio_spec in args.ratios:
        ratio_value = float(ratio_spec.split(":")[0])
        ratio_name = ratio_spec.split(":")[1]
        for seed in args.seeds:
            support_pool = make_low_resource_subset(train, ratio_value, seed)
            audit_lines.append(f"\n## ratio={ratio_name} seed={seed}: support_pool={len(support_pool)}")
            for shot in args.shots:
                ep_df = sample_episodes(
                    support_pool=support_pool, query_pool=query,
                    ratio_name=ratio_name, ratio=ratio_value,
                    shot=shot, seed=seed,
                    n_way=args.n_way, q_per_class=args.q_per_class,
                    n_episodes=args.n_episodes,
                )
                errors = audit_episode_df(ep_df, n_way=args.n_way, shot=shot,
                                          q_per_class=args.q_per_class,
                                          n_episodes=args.n_episodes)
                out_file = out_dir / f"episodes_r{ratio_name}_s{shot}_seed{seed}.parquet"
                ep_df.to_parquet(out_file, index=False)
                status = "OK" if not errors else f"{len(errors)} ERRORS"
                audit_lines.append(f"  shot={shot}: {out_file.name} rows={len(ep_df)} eps={ep_df['episode_id'].nunique()} [{status}]")
                for e in errors:
                    audit_lines.append(f"    - {e}")

    audit_path = out_dir / "EPISODE_AUDIT.md"
    audit_path.write_text("\n".join(audit_lines), encoding="utf-8")
    print(f"Saved audit to {audit_path}")


if __name__ == "__main__":
    main()
