#!/usr/bin/env python3
"""Evaluate the Linear-LPT and ResMLP transport variants reported in Table IV."""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)

from models.raga.gine_encoder import GINEEncoder
from models.raga.raga_pb import (
    CrossModalPrototypeTranslator,
    HRRPSourcePrototypeBank,
    train_cpt,
)

ISAR_GD = os.path.join(PROJ, "data/processed/raga/graphs/isar")
ISAR_IDX = os.path.join(PROJ, "data/processed/raga/graphs/isar_graph_index.parquet")
DEFAULT_RUNS = [
    "r5pct_s1_seed0_p4_gpu0",
    "r5pct_s1_seed1_p4_gpu0",
    "r5pct_s1_seed2_p4_gpu1",
    "r5pct_s1_seed3_p4_gpu1",
    "r5pct_s1_seed4_p4_gpu2",
]


class LinearLPT(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.W = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        return F.normalize(self.W(x), dim=-1)


def evaluate_transport(episodes, class_order, hrrp_prototypes, transport, alpha):
    with torch.no_grad():
        device = next(transport.parameters()).device
        source = torch.stack([hrrp_prototypes[name] for name in class_order]).to(device)
        translated = F.normalize(transport(source), dim=-1).cpu()
        prior_by_class = {name: translated[i] for i, name in enumerate(class_order)}
        graph_accuracies = []
        fused_accuracies = []
        for episode in episodes:
            support = F.normalize(episode["support_prototypes"], dim=-1)
            query = F.normalize(episode["query_embeddings"], dim=-1)
            labels = episode["query_labels"]
            priors = torch.stack([prior_by_class[name] for name in episode["class_ids"]])
            fused = F.normalize((1 - alpha) * support + alpha * priors, dim=-1)
            graph_accuracies.append(
                ((query @ support.T).argmax(-1) == labels).float().mean().item()
            )
            fused_accuracies.append(
                ((query @ fused.T).argmax(-1) == labels).float().mean().item()
            )
    return float(np.mean(graph_accuracies)), float(np.mean(fused_accuracies))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default=os.path.join(PROJ, "outputs/raga_pb/runs"))
    parser.add_argument("--run-names", nargs="+", default=DEFAULT_RUNS)
    parser.add_argument("--hspb", default=os.path.join(PROJ, "reports/raga/experiments/stage3/hspb_pb.pt"))
    parser.add_argument("--output-dir", default=os.path.join(PROJ, "reports/raga/experiments/transport_ablation"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    index = pd.read_parquet(ISAR_IDX)
    index = index[index["graph_valid"]]
    hspb = HRRPSourcePrototypeBank()
    hspb.load(args.hspb)
    class_order = sorted(hspb.prototypes)
    rows = []

    for run_name in args.run_names:
        run_dir = os.path.join(args.runs_dir, run_name)
        with open(os.path.join(run_dir, "config.yaml"), encoding="utf-8") as file:
            config = yaml.safe_load(file)
        with open(os.path.join(run_dir, "subset_ids.json"), encoding="utf-8") as file:
            subset = json.load(file)
        cache = torch.load(os.path.join(run_dir, "eval_cache.pt"), map_location="cpu", weights_only=False)
        episodes = cache["episodes"]
        alpha = float(config["alpha"])

        linear = LinearLPT().to(device)
        linear.load_state_dict(torch.load(os.path.join(run_dir, "lpt.pt"), map_location=device, weights_only=True))
        linear.eval()
        graph_acc, linear_acc = evaluate_transport(
            episodes, class_order, hspb.prototypes, linear, alpha
        )

        encoder = GINEEncoder().to(device)
        encoder.load_state_dict(
            torch.load(os.path.join(run_dir, "enc_isar_best.pt"), map_location=device, weights_only=True)
        )
        encoder.eval()
        subset_ids = sorted(subset["sample_ids"])
        subset_index = index.loc[subset_ids]
        isar_cache = {
            i: torch.load(
                os.path.join(ISAR_GD, f"{index.loc[i, 'sample_id']}.pt"),
                map_location="cpu",
                weights_only=False,
            )
            for i in subset_ids
        }
        resmlp = CrossModalPrototypeTranslator().to(device)
        resmlp, _ = train_cpt(
            resmlp,
            hspb,
            encoder,
            isar_cache,
            subset_index,
            device=device,
            bootstrap_pairs_per_class=50,
            isar_sample_size=16,
            epochs=200,
            lr=1e-3,
            lambda_reg=0.01,
        )
        _, resmlp_acc = evaluate_transport(
            episodes, class_order, hspb.prototypes, resmlp, alpha
        )
        rows.append({
            "run": run_name,
            "seed": config["seed"],
            "graph": graph_acc,
            "linear_lpt": linear_acc,
            "resmlp": resmlp_acc,
        })
        print(f"{run_name}: graph={graph_acc:.2%}, Linear={linear_acc:.2%}, ResMLP={resmlp_acc:.2%}")

    frame = pd.DataFrame(rows)
    frame.to_csv(os.path.join(args.output_dir, "per_seed_results.csv"), index=False)
    print(frame[["graph", "linear_lpt", "resmlp"]].mean().apply(lambda value: f"{value:.2%}"))


if __name__ == "__main__":
    main()
