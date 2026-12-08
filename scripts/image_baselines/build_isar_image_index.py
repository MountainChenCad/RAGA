#!/usr/bin/env python3
"""B0: 从 isar manifest 构建干净的 ISAR 图像索引。"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

SEEN_CLASSES = ["EP-3E", "F18", "F22", "F35", "IDF", "QQY"]
CLASS_TO_ID = {c: i for i, c in enumerate(SEEN_CLASSES)}


def read_manifest(path: str) -> pd.DataFrame:
    if path.endswith(".jsonl"):
        return pd.read_json(path, lines=True)
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    if path.endswith(".csv"):
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file type: {path}")


def assign_phi_split(phi):
    if 0 <= phi <= 42:
        return "train"
    if 43 <= phi <= 47:
        return "val"
    if 48 <= phi <= 60:
        return "test"
    return "other"


def build_index(manifest_path: str, out_path: str):
    df = read_manifest(manifest_path)

    path_col = "filepath"
    phi_col = "phi_raw"
    class_col = "class_name"
    sample_col = "sample_id"

    out = pd.DataFrame()
    out["sample_id"] = df[sample_col]
    out["image_path"] = df[path_col].astype(str)
    out["source_filepath"] = df[path_col].astype(str)
    out["class_name"] = df[class_col].astype(str)
    out["phi"] = df[phi_col].astype(float)
    out["theta"] = df["theta"].astype(float) if "theta" in df.columns else np.nan

    # provenance columns
    for c in ["hard_split", "split", "pose_key"]:
        if c in df.columns:
            out[f"manifest_{c}"] = df[c]

    # filter to 6 seen classes
    out = out[out["class_name"].isin(SEEN_CLASSES)].copy()
    out["class_id"] = out["class_name"].map(CLASS_TO_ID).astype(int)
    out["split"] = out["phi"].apply(assign_phi_split)
    out = out[out["split"].isin(["train", "val", "test"])].copy()

    # path audit
    out["image_exists"] = out["image_path"].apply(lambda p: Path(p).exists())

    # stable order
    out = out.sort_values(["class_id", "phi", "sample_id"]).reset_index(drop=True)

    # sanity checks
    if out["sample_id"].duplicated().any():
        dup = out[out["sample_id"].duplicated()]["sample_id"].head().tolist()
        raise ValueError(f"Duplicate sample_id found: {dup}")

    missing_paths = int((~out["image_exists"]).sum())

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)

    # audit report
    audit_lines = []
    audit_lines.append("# ISAR Image Index Audit\n")
    audit_lines.append(f"Source manifest: `{manifest_path}`")
    audit_lines.append(f"Output index: `{out_path}`")
    audit_lines.append(f"Total rows: {len(out)}")
    audit_lines.append(f"Missing image paths: {missing_paths}")
    audit_lines.append("")
    audit_lines.append("## Split counts")
    split_counts = out.groupby("split").size()
    for sp in ["train", "val", "test"]:
        audit_lines.append(f"- {sp}: {int(split_counts.get(sp, 0))}")
    audit_lines.append("")
    audit_lines.append("## Counts by split and class")
    table = out.pivot_table(index="class_name", columns="split", values="sample_id",
                            aggfunc="count", fill_value=0)
    audit_lines.append(str(table))
    audit_lines.append("")
    audit_lines.append("## Phi ranges by split")
    for sp, g in out.groupby("split"):
        audit_lines.append(f"- {sp}: phi [{g['phi'].min()}, {g['phi'].max()}], n={len(g)}")
    audit_lines.append("")
    audit_lines.append("## Columns")
    audit_lines.append(", ".join(out.columns.tolist()))

    audit_path = out_path.with_name(out_path.stem + "_audit.md")
    audit_path.write_text("\n".join(audit_lines), encoding="utf-8")

    print(f"Saved index: {out_path}")
    print(f"Saved audit: {audit_path}")
    print(table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/processed/raga/isar_manifest.jsonl")
    parser.add_argument("--out", default="data/processed/raga/isar_image_index.parquet")
    args = parser.parse_args()
    build_index(args.manifest, args.out)


if __name__ == "__main__":
    main()
