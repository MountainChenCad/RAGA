#!/usr/bin/env python3
"""合并所有 B1/B2 image + aligned graph predictions 到一个总文件。"""
import pandas as pd
from pathlib import Path
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="reports/raga_image_baselines_v1/raw")
    ap.add_argument("--out", default="reports/raga_image_baselines_v1/raw/all_cross_representation_predictions.csv")
    args = ap.parse_args()

    raw = Path(args.raw_dir)
    files = sorted(raw.glob("pred_*.csv"))
    # 排除已有的 all_ 合并文件
    files = [f for f in files if not f.name.startswith("all_")]

    print(f"Found {len(files)} prediction files")

    dfs = []
    for f in files:
        d = pd.read_csv(f)

        # 统一列名
        if "eval_shot" not in d.columns and "shot" in d.columns:
            d["eval_shot"] = d["shot"]
        if "train_shot" not in d.columns:
            d["train_shot"] = "N/A"
        if "encoder" not in d.columns:
            d["encoder"] = ""
        if "pretrained" not in d.columns:
            d["pretrained"] = ""
        if "train_mode" not in d.columns:
            d["train_mode"] = ""
        if "checkpoint_selection" not in d.columns:
            d["checkpoint_selection"] = ""
        if "episode_alignment" not in d.columns:
            d["episode_alignment"] = ""
        if "evaluator" not in d.columns:
            d["evaluator"] = ""

        # 确保 correct 是 int
        d["correct"] = d["correct"].astype(int)

        # 统一 ratio 格式
        if "ratio" in d.columns:
            d["ratio"] = d["ratio"].astype(str)
        if "eval_shot" in d.columns:
            d["eval_shot"] = d["eval_shot"].astype(int)

        dfs.append(d)
        print(f"  {f.name}: {len(d)} rows, method={d['method'].iloc[0] if 'method' in d.columns else '?'}")

    all_df = pd.concat(dfs, ignore_index=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(out, index=False)
    print(f"\nMerged: {len(all_df)} rows -> {out}")

    # 快速汇总
    if "method" in all_df.columns and "ratio" in all_df.columns:
        summary = all_df.groupby(["method", "ratio", "eval_shot"])["correct"].agg(["mean", "count"]).reset_index()
        summary["acc"] = (summary["mean"] * 100).round(2)
        print("\nQuick summary:")
        for _, r in summary.iterrows():
            print(f"  {r['method']:30s} {r['ratio']:>6s} s{r['eval_shot']}: {r['acc']:6.2f}% (n={int(r['count'])})")


if __name__ == "__main__":
    main()
