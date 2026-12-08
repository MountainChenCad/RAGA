#!/usr/bin/env python3
"""Train the source HRRP encoder and build the HSPB used by RAGA-PB."""

import argparse
import copy
import os
import sys
import time

import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader as PygLoader

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "scripts"))

from episodes.episode_sampler import EpisodeSampler
from models.raga.gine_encoder import GINEEncoder
from models.raga.proto_head import ProtoClassifier
from models.raga.raga_pb import HRRPSourcePrototypeBank

HRRP_GD = os.path.join(PROJ, "data/processed/raga/graphs/hrrp")
HRRP_IDX = os.path.join(PROJ, "data/processed/raga/graphs/hrrp_graph_index.parquet")


def train_hrrp_encoder(graphs, index, device, train_eps):
    encoder = GINEEncoder().to(device)
    classifier = ProtoClassifier().to(device)
    sampler = EpisodeSampler(index, "random", support_split="train", seed=0)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(classifier.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )

    for step in range(train_eps):
        encoder.train()
        optimizer.zero_grad()
        support_ids, query_ids, _ = sampler.sample(5, 1, 10)
        support = [graphs[i].to(device) for i in support_ids]
        query = [graphs[i].to(device) for i in query_ids]
        support_classes = [index.loc[i, "class_name"] for i in support_ids]
        chosen = sorted(set(support_classes))
        class_to_local = {name: i for i, name in enumerate(chosen)}
        support_labels = torch.tensor(
            [class_to_local[name] for name in support_classes],
            dtype=torch.long,
            device=device,
        )
        query_labels = torch.tensor(
            [class_to_local[index.loc[i, "class_name"]] for i in query_ids],
            dtype=torch.long,
            device=device,
        )
        try:
            batch = next(iter(PygLoader(support + query, batch_size=len(support + query), shuffle=False)))
        except (ValueError, RuntimeError):
            continue
        embeddings, _ = encoder(batch)
        logits, _ = classifier(
            embeddings[:len(support)], support_labels, len(chosen), embeddings[len(support):]
        )
        nn.CrossEntropyLoss()(logits, query_labels).backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 5.0)
        optimizer.step()

        if (step + 1) % 500 == 0:
            accuracy = (logits.argmax(-1) == query_labels).float().mean().item()
            print(f"HRRP step {step + 1}: train_acc={accuracy:.2%}")

    encoder.eval()
    return encoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-eps", type=int, default=3000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--output-dir",
        default=os.path.join(PROJ, "reports/raga/experiments/stage3"),
    )
    args = parser.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    index = pd.read_parquet(HRRP_IDX)
    index = index[index["graph_valid"]]
    train_index = index[index["hard_split"] == "train"]
    graphs = {}
    start = time.time()
    for i, row in train_index.iterrows():
        graphs[i] = torch.load(
            os.path.join(HRRP_GD, f"{row['sample_id']}.pt"),
            weights_only=False,
        )
    print(f"Loaded {len(graphs)} HRRP graphs in {time.time() - start:.0f}s")

    encoder = train_hrrp_encoder(graphs, index, device, args.train_eps)
    encoder_path = os.path.join(args.output_dir, "hrrp_encoder_pb.pt")
    torch.save(copy.deepcopy(encoder.state_dict()), encoder_path)

    hspb = HRRPSourcePrototypeBank()
    hspb.build(encoder, HRRP_GD, index, device=device)
    hspb_path = os.path.join(args.output_dir, "hspb_pb.pt")
    hspb.save(hspb_path)
    print(f"Saved HRRP encoder: {encoder_path}")
    print(f"Saved HSPB: {hspb_path}")


if __name__ == "__main__":
    main()
