#!/usr/bin/env python3
"""聚合 B1+B2 所有 image baseline results，输出表格。"""
from pathlib import Path
import pandas as pd
import numpy as np

raw = Path("reports/raga_image_baselines_v1/raw")
tables = Path("reports/raga_image_baselines_v1/tables")
tables.mkdir(parents=True, exist_ok=True)

files = sorted(raw.glob("pred_*.csv"))
print(f"Found {len(files)} prediction files")

dfs = []
for f in files:
    d = pd.read_csv(f)
    # normalize: B1 uses 'shot', B2 uses 'eval_shot' — unify to 'eval_shot'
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
    dfs.append(d)

all_df = pd.concat(dfs, ignore_index=True)
all_df.to_csv(raw / "all_baseline_predictions.csv", index=False)
print(f"Merged: {len(all_df)} rows")

# seed accuracy
group_cols = ["method", "ratio", "eval_shot", "seed"]

# check which method-specific columns exist
extra_cols = ["encoder", "pretrained", "train_mode", "train_shot", "checkpoint_selection"]
available_extra = [c for c in extra_cols if c in all_df.columns]

seed_acc = all_df.groupby(group_cols)["correct"].mean().reset_index()
seed_acc["acc"] = seed_acc["correct"] * 100

# per-method per-setting aggregate
agg_cols = [c for c in group_cols if c != "seed"]
rows = []
for keys, g in seed_acc.groupby(agg_cols):
    if not isinstance(keys, tuple):
        keys = (keys,)
    vals = g["acc"].to_numpy()
    mean = vals.mean()
    std = vals.std(ddof=1) if len(vals) > 1 else 0.0
    ci = 1.96 * std / np.sqrt(len(vals)) if len(vals) > 1 else 0.0

    row = {}
    for i, c in enumerate(agg_cols):
        row[c] = keys[i]
    row["mean_acc"] = round(mean, 2)
    row["std_acc"] = round(std, 2)
    row["ci95_low"] = round(mean - ci, 2)
    row["ci95_high"] = round(mean + ci, 2)
    row["n_seeds"] = len(vals)
    row["seeds_detail"] = ", ".join(f"{v:.2f}" for v in vals)

    # add metadata from first entry
    first_file = all_df[all_df["method"] == row.get("method", "")]
    for ec in available_extra:
        val = first_file[ec].iloc[0] if len(first_file) > 0 else ""
        row[ec] = val

    rows.append(row)

out = pd.DataFrame(rows)

# sort logically: B1 frozen first, then B2
method_order = [
    "ImageProtoNet-R18-Frozen", "SimpleShot-R18-Frozen", "MatchingNet-R18-Frozen",
    "RFS-linear-R18-Frozen", "RelationNet-R18-FrozenHead",
    "Baseline++-R18-FT", "ImageProtoNet-R18-EpiFT",
    "ImageProtoNet-Conv4-Scratch",
]
if "method" in out.columns:
    out["_sort"] = out["method"].apply(lambda m: method_order.index(m) if m in method_order else 99)
    out = out.sort_values(["_sort", "ratio", "eval_shot" if "eval_shot" in out.columns else "shot"]).drop(columns=["_sort"])

out.to_csv(tables / "table_image_baselines_all.csv", index=False)

# pretty print
print("\n=== All Image Baselines ===")
print_cols = ["method", "ratio"]
if "eval_shot" in out.columns:
    print_cols.append("eval_shot")
print_cols += ["mean_acc", "std_acc", "n_seeds"]
print(out[print_cols].to_string(index=False))

print(f"\nSaved tables to {tables}/")
