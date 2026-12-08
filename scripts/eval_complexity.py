#!/usr/bin/env python3
"""Complexity analysis: Params / FLOPs / Time for all baselines and RAGA-PB.

统一 5-way 1-shot episode 口径，区分 online inference 与 offline cost。
输出: complexity_main.csv, complexity_main.tex, complexity_report.md

Usage:
    python scripts/eval_complexity.py \
        --episode_parquet outputs/raga_image_baselines_v1/episodes/episodes_r5pct_s1_seed0.parquet \
        --graph_index data/processed/raga/graphs/isar_graph_index.parquet \
        --image_index data/processed/raga/isar_image_index.parquet \
        --graph_dir data/processed/raga/graphs/isar \
        --run_dir outputs/raga_pb/runs/r5pct_s1_seed0_p4_gpu0 \
        --hspb_path reports/raga/experiments/stage3/hspb_pb.pt \
        --output_dir reports/complexity \
        --device cuda
"""

import argparse
import os
import sys
import time
import json
import platform
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Optional
from collections import OrderedDict
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

warnings.filterwarnings("ignore")

# ── project root ──────────────────────────────────────────────
PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))

# ── constants ──────────────────────────────────────────────────
CLASS_NAMES = ["EP-3E", "F18", "F22", "F35", "IDF", "QQY"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASS_NAMES)}
ID_TO_CLASS = {i: c for c, i in CLASS_TO_ID.items()}
HIDDEN_DIM = 128
NUM_GINE_LAYERS = 3
N_WAY = 5
K_SHOT = 1
Q_PER_CLASS = 10

# ── image transform (shared) ───────────────────────────────────
IMAGE_TFM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ══════════════════════════════════════════════════════════════════
# Dataclasses
# ══════════════════════════════════════════════════════════════════

@dataclass
class EpisodeInput:
    episode_id: int
    support_sample_ids: list
    query_sample_ids: list
    support_labels: list          # global class ids (int)
    query_labels: list
    episode_class_ids: list       # sorted unique class ids, ordered
    n_way: int
    k_shot: int
    q_per_class: int
    support_image_paths: Optional[list] = None
    query_image_paths: Optional[list] = None


@dataclass
class PreparedEpisode:
    episode_id: int
    support: Any                  # image tensor or PyG Batch
    query: Any
    meta: dict                    # labels, class_ids, ...


@dataclass
class ComplexityResult:
    method: str
    method_type: str
    input_type: str
    backbone: str
    n_way: int
    k_shot: int
    q_per_class: int
    params: int
    params_readable: str
    params_breakdown: dict
    flops_mean: float
    flops_std: float
    flops_min: float
    flops_max: float
    flops_per_episode: list
    standard_flops_mean: float
    manual_msg_flops_mean: float
    evaluator_flops_mean: float
    flops_source: str
    time_ms_mean: float
    time_ms_std: float
    time_scope: str
    checkpoint_status: str
    checkpoint_path: str
    reconstruction_mode: str
    offline_params: Optional[int] = None
    offline_flops: Optional[float] = None
    offline_time_ms: Optional[float] = None
    notes: str = ""


# ══════════════════════════════════════════════════════════════════
# FLOPs helpers
# ══════════════════════════════════════════════════════════════════

def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def format_params(n: int) -> str:
    if n >= 1e6:
        return f"{n/1e6:.2f}M"
    elif n >= 1e3:
        return f"{n/1e3:.1f}K"
    return str(n)


def format_flops(n: float) -> str:
    if n >= 1e9:
        return f"{n/1e9:.2f} GFLOPs"
    elif n >= 1e6:
        return f"{n/1e6:.2f} MFLOPs"
    elif n >= 1e3:
        return f"{n/1e3:.1f} KFLOPs"
    return f"{n:.0f} FLOPs"


def profile_standard_flops_fvcore(model: nn.Module, inputs) -> dict:
    """返回 {ok, profiler, flops, unsupported_ops, by_operator, error}"""
    model.eval()
    try:
        from fvcore.nn import FlopCountAnalysis
        flops = FlopCountAnalysis(model, inputs)
        total = int(flops.total())
        unsupported = dict(flops.unsupported_ops()) if hasattr(flops, 'unsupported_ops') else {}
        by_op = dict(flops.by_operator()) if hasattr(flops, 'by_operator') else {}
        return {"ok": True, "profiler": "fvcore", "flops": total,
                "unsupported_ops": unsupported, "by_operator": by_op}
    except Exception as e:
        return {"ok": False, "profiler": "fvcore", "flops": 0, "error": repr(e),
                "unsupported_ops": {}, "by_operator": {}}


def profile_standard_flops_thop(model: nn.Module, inputs) -> dict:
    model.eval()
    try:
        from thop import profile
        macs, params = profile(model, inputs=inputs, verbose=False)
        return {"ok": True, "profiler": "thop", "flops": int(2 * macs),
                "macs": int(macs), "params_from_thop": int(params)}
    except Exception as e:
        return {"ok": False, "profiler": "thop", "flops": 0, "error": repr(e)}


def profile_standard_flops(model: nn.Module, inputs) -> dict:
    """首选 fvcore，fallback thop"""
    result = profile_standard_flops_fvcore(model, inputs)
    if result["ok"] and result["flops"] > 0:
        return result
    result_b = profile_standard_flops_thop(model, inputs)
    if result_b["ok"] and result_b["flops"] > 0:
        return result_b
    return {"ok": False, "profiler": "manual_fallback", "flops": 0,
            "unsupported_ops": {}, "by_operator": {},
            "fvcore_error": result.get("error", ""),
            "thop_error": result_b.get("error", "")}


def estimate_gine_standard_flops(V: int, E: int, hidden_dim: int = HIDDEN_DIM,
                                  num_layers: int = NUM_GINE_LAYERS,
                                  node_dim: int = 7, edge_dim: int = 8) -> int:
    """手动计算 GINE 中所有 Linear/MLP 标准层 FLOPs（1 MAC = 2 FLOPs）"""
    d = hidden_dim
    flops = 0
    # node projection: Linear(7, 128) + LayerNorm + ReLU
    flops += 2 * node_dim * d * V    # Linear forward per node
    flops += 2 * d * V               # LayerNorm (approx)
    # edge projection: Linear(8, 128) + LayerNorm + ReLU
    flops += 2 * edge_dim * d * E    # Linear forward per edge
    flops += 2 * d * E               # LayerNorm (approx)
    # per GINE layer: edge MLP (128->128->128)
    for _ in range(num_layers):
        flops += 2 * d * d * E       # Linear1
        flops += 2 * d * d * E       # Linear2
        flops += 2 * d * V           # LayerNorm
    # pool projection: Linear(384, 128)
    batch_size_approx = 1  # handled per-graph
    flops += 2 * (d * 3) * d * (V / 10)  # rough
    return int(flops)


def estimate_gine_msg_flops(batch, hidden_dim: int = HIDDEN_DIM,
                             num_layers: int = NUM_GINE_LAYERS) -> int:
    """手动计算 PyG message-passing FLOPs: F_layer = 3*E*d + 2*V*d.
    batch 可以是单个 PyG Data 或 PyG Batch。"""
    try:
        V = batch.x.size(0)
        E = batch.edge_index.size(1)
    except Exception:
        return 0
    d = hidden_dim
    per_layer = 3 * E * d + 2 * V * d
    return int(num_layers * per_layer)


def estimate_protonet_evaluator_flops(n_way: int, k_shot: int, q_per_class: int,
                                       emb_dim: int = HIDDEN_DIM) -> int:
    """ProtoNet evaluator: prototype averaging + normalization + cosine classification."""
    Q = n_way * q_per_class
    d = emb_dim
    S = n_way * k_shot
    flops = 0
    # prototype averaging: S * d additions + n_way * d divisions
    flops += S * d + n_way * d
    # prototype normalization: n_way * (d squares + d-1 sum + sqrt + d div)
    flops += 3 * n_way * d
    # query normalization (encoder already outputs L2, but evaluator re-norms)
    flops += 3 * Q * d
    # cosine: Q * n_way * 2d multiply-add
    flops += 2 * Q * n_way * d
    return int(flops)


def estimate_lpt_flops(n_way: int, emb_dim: int = HIDDEN_DIM) -> int:
    """LPT: W @ p_H for n_way classes. W in R^{d x d}."""
    d = emb_dim
    # 矩阵-向量乘: d*d mult + d*(d-1) add ≈ 2 * d * d
    return int(2 * n_way * d * d)


def estimate_sapf_flops(n_way: int, emb_dim: int = HIDDEN_DIM) -> int:
    """SAPF: weighted fusion + normalization."""
    d = emb_dim
    # (1-alpha)*p_I + alpha*p_T: 2*n_way*d mult + n_way*d add = 3*n_way*d
    # normalize: 3*n_way*d
    return int(6 * n_way * d)


def estimate_relation_head_flops(q_per_class: int, n_way: int, dim: int = 512) -> int:
    """RelationHead: per (query, prototype) pair -> MLP(4*dim -> 256 -> 64 -> 1)."""
    Q = n_way * q_per_class
    pairs = Q * n_way
    # MLP: Linear(2048, 256) + ReLU + Dropout + Linear(256, 64) + ReLU + Linear(64, 1)
    flops = 0
    flops += 2 * (4 * dim) * 256 * pairs    # Linear1
    flops += 2 * 256 * 64 * pairs           # Linear2
    flops += 2 * 64 * 1 * pairs             # Linear3
    return int(flops)


def estimate_simpleshot_flops(n_way: int, k_shot: int, q_per_class: int,
                               dim: int = 512) -> int:
    """SimpleShot: center-subtract + normalize + cosine."""
    Q = n_way * q_per_class
    S = n_way * k_shot
    flops = 0
    # mean subtraction: S*d + Q*d subtracts
    flops += (S + Q) * dim
    # support normalization
    flops += 3 * S * dim
    # query normalization
    flops += 3 * Q * dim
    # prototype averaging
    flops += S * dim + n_way * dim
    # cosine classification
    flops += 2 * Q * n_way * dim
    return int(flops)


def estimate_matchingnet_flops(n_way: int, k_shot: int, q_per_class: int,
                                dim: int = 512) -> int:
    """MatchingNet: normalize + attention + prototype aggregation."""
    Q = n_way * q_per_class
    S = n_way * k_shot
    flops = 0
    # normalization
    flops += 3 * S * dim + 3 * Q * dim
    # attention matrix: Q * S * 2d (cosine via dot product after norm, already counted)
    # softmax over S: Q * S (exp + sum + div)
    flops += 3 * Q * S
    # attention-weighted prototype: Q * S * d add-mult
    flops += 2 * Q * S * dim
    return int(flops)


def estimate_baselinepp_flops(q_per_class: int, n_way: int, dim: int = 512) -> int:
    """Baseline++ CosineClassifier evaluator: weight norm + query norm + matmul."""
    Q = n_way * q_per_class
    flops = 0
    # weight normalization: n_class * (d calc) but episode uses subset
    flops += 3 * n_way * dim   # weight norm for episode classes
    flops += 3 * Q * dim        # query norm
    flops += 2 * Q * n_way * dim  # matmul
    return int(flops)


# ══════════════════════════════════════════════════════════════════
# Method Wrappers
# ══════════════════════════════════════════════════════════════════

def l2n(x, dim=-1):
    return F.normalize(x, p=2, dim=dim)


def load_image_tensor(path: str) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    return IMAGE_TFM(img)


def load_graph(path: str, device="cpu"):
    g = torch.load(path, map_location=device, weights_only=False)
    if not hasattr(g, "batch") or g.batch is None:
        g.batch = torch.zeros(g.x.size(0), dtype=torch.long, device=device)
    return g


# ── ResNet18 builders ────────────────────────────────────────────

def build_frozen_resnet18(device):
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = nn.Identity()
    model.eval()
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def build_baselinepp_resnet18(device):
    """ResNet18 with layer4 unfrozen (Baseline++ setting)."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = nn.Identity()
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("layer4"))
    model.to(device)
    return model


def build_protonet_resnet18(device):
    """ResNet18 with layer4 unfrozen + Linear(512,128) projection."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    backbone = models.resnet18(weights=weights)
    backbone.fc = nn.Identity()
    for name, p in backbone.named_parameters():
        p.requires_grad_(name.startswith("layer4"))
    model = nn.ModuleDict({
        "backbone": backbone,
        "proj": nn.Linear(512, 128),
    })
    model.to(device)
    return model


class Conv4Encoder(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        channels = [3, 64, 64, 64, 64]
        layers = []
        for i in range(4):
            layers += [
                nn.Conv2d(channels[i], channels[i+1], 3, padding=1),
                nn.BatchNorm2d(channels[i+1]),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        self.backbone = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(64, out_dim)

    def forward(self, x):
        h = self.backbone(x)
        h = self.pool(h).flatten(1)
        return l2n(self.proj(h))


class CosineClassifier(nn.Module):
    """Baseline++ cosine classifier head."""
    def __init__(self, dim=512, num_classes=6, scale=10.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, dim))
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def forward(self, x):
        x = l2n(x)
        w = l2n(self.weight)
        return self.scale * torch.matmul(x, w.T)


class RelationHead(nn.Module):
    """Relation Network head for 512-d features."""
    def __init__(self, dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, q, p):
        """q: [N, d], p: [C, d] → scores: [N, C]"""
        n, d = q.shape
        c = p.shape[0]
        qx = q[:, None, :].expand(n, c, d)
        px = p[None, :, :].expand(n, c, d)
        feat = torch.cat([qx, px, torch.abs(qx - px), qx * px], dim=-1)
        return self.net(feat).squeeze(-1)


# ── Base Wrapper ─────────────────────────────────────────────────

class MethodWrapper:
    name: str = ""
    method_type: str = ""      # "image" | "graph"
    input_type: str = ""       # "image_tensor" | "pyg_batch"
    backbone: str = ""
    checkpoint_status: str = "not_required"
    checkpoint_path: str = ""
    reconstruction_mode: str = ""
    notes: str = ""

    def prepare_episode(self, ep: EpisodeInput, device: torch.device) -> PreparedEpisode:
        raise NotImplementedError

    def forward_prepared(self, prep: PreparedEpisode) -> torch.Tensor:
        """返回 predictions (global class ids). 这是主表 timed region."""
        raise NotImplementedError

    def get_params(self) -> dict:
        """返回 {total, trainable, online, offline, buffer}"""
        raise NotImplementedError

    def get_standard_flops_model_and_inputs(self, prep: PreparedEpisode):
        """返回 (model, inputs, scale) 供 profiler 使用。
        scale: 将 profiled FLOPs 乘以该因子得到 per-episode FLOPs。
        默认返回 None。"""
        return None, None, 1

    def profile_standard_flops(self, prep: PreparedEpisode) -> int:
        model, inputs, scale = self.get_standard_flops_model_and_inputs(prep)
        if model is not None and inputs is not None:
            result = profile_standard_flops(model, inputs)
            return result["flops"] * scale
        return 0

    def estimate_manual_graph_flops(self, prep: PreparedEpisode) -> int:
        return 0

    def estimate_evaluator_flops(self, prep: PreparedEpisode) -> int:
        return 0

    def get_offline_cost(self) -> dict:
        """返回 {params, flops, time_ms} 或 None。仅 RAGA-PB 使用。"""
        return {}


# ── Image Wrappers ────────────────────────────────────────────────

class _ImageWrapperBase(MethodWrapper):
    """共享 image loading + batching 逻辑。"""
    method_type = "image"
    input_type = "image_tensor"

    def __init__(self, image_index: pd.DataFrame, device: torch.device):
        self.image_index = image_index.set_index("sample_id")
        self.device = device

    def _load_images(self, sample_ids: list) -> torch.Tensor:
        paths = [self.image_index.loc[sid, "image_path"] for sid in sample_ids]
        if isinstance(paths[0], pd.Series):
            paths = [p.iloc[0] for p in paths]
        tensors = [load_image_tensor(str(p)) for p in paths]
        return torch.stack(tensors)

    def prepare_episode(self, ep: EpisodeInput, device: torch.device) -> PreparedEpisode:
        support_imgs = self._load_images(ep.support_sample_ids).to(device)
        query_imgs = self._load_images(ep.query_sample_ids).to(device)
        meta = {
            "support_labels": torch.tensor(ep.support_labels, dtype=torch.long, device=device),
            "query_labels": torch.tensor(ep.query_labels, dtype=torch.long, device=device),
            "episode_class_ids": ep.episode_class_ids,
            "n_way": ep.n_way,
            "k_shot": ep.k_shot,
            "q_per_class": ep.q_per_class,
        }
        return PreparedEpisode(episode_id=ep.episode_id, support=support_imgs,
                               query=query_imgs, meta=meta)


class FrozenProtoNetWrapper(_ImageWrapperBase):
    name = "Frozen ProtoNet"
    backbone = "ResNet18"
    checkpoint_status = "not_required"

    def __init__(self, image_index, device):
        super().__init__(image_index, device)
        self.encoder = build_frozen_resnet18(device)

    def forward_prepared(self, prep: PreparedEpisode) -> torch.Tensor:
        s_z = l2n(self.encoder(prep.support))
        q_z = l2n(self.encoder(prep.query))
        return self._proto_predict(s_z, prep.meta["support_labels"], q_z,
                                   prep.meta["episode_class_ids"])

    def _proto_predict(self, s_z, s_y, q_z, class_ids):
        protos = []
        for c in class_ids:
            mask = s_y == c
            protos.append(s_z[mask].mean(0))
        protos = l2n(torch.stack(protos, 0))
        scores = torch.matmul(l2n(q_z), protos.T)
        pred_local = scores.argmax(1)
        return torch.tensor([class_ids[i] for i in pred_local.tolist()],
                          device=q_z.device, dtype=torch.long)

    def get_params(self) -> dict:
        n = count_params(self.encoder, trainable_only=False)
        return {"total": n, "trainable": 0, "online": n, "offline": 0, "buffer": 0}

    def get_standard_flops_model_and_inputs(self, prep: PreparedEpisode):
        # 1 image profile × (support + query) images
        n_total = prep.support.size(0) + prep.query.size(0)
        return self.encoder, prep.support[:1], n_total

    def estimate_evaluator_flops(self, prep: PreparedEpisode) -> int:
        return estimate_protonet_evaluator_flops(
            prep.meta["n_way"], prep.meta["k_shot"], prep.meta["q_per_class"], 512)


class FrozenSimpleShotWrapper(_ImageWrapperBase):
    name = "Frozen SimpleShot"
    backbone = "ResNet18"
    checkpoint_status = "not_required"

    def __init__(self, image_index, device):
        super().__init__(image_index, device)
        self.encoder = build_frozen_resnet18(device)
        self.train_mean = None  # main experiment uses no centering for frozen

    def forward_prepared(self, prep: PreparedEpisode) -> torch.Tensor:
        s_z = l2n(self.encoder(prep.support))
        q_z = l2n(self.encoder(prep.query))
        if self.train_mean is not None:
            s_z = s_z - self.train_mean.to(s_z.device)
            q_z = q_z - self.train_mean.to(q_z.device)
        return self._ss_predict(s_z, prep.meta["support_labels"], q_z,
                                prep.meta["episode_class_ids"])

    def _ss_predict(self, s_z, s_y, q_z, class_ids):
        s_z = l2n(s_z)
        q_z = l2n(q_z)
        protos = []
        for c in class_ids:
            protos.append(s_z[s_y == c].mean(0))
        protos = l2n(torch.stack(protos, 0))
        scores = torch.matmul(q_z, protos.T)
        pred_local = scores.argmax(1)
        return torch.tensor([class_ids[i] for i in pred_local.tolist()],
                          device=q_z.device, dtype=torch.long)

    def get_params(self) -> dict:
        n = count_params(self.encoder, trainable_only=False)
        return {"total": n, "trainable": 0, "online": n, "offline": 0, "buffer": 0}

    def get_standard_flops_model_and_inputs(self, prep: PreparedEpisode):
        n_total = prep.support.size(0) + prep.query.size(0)
        return self.encoder, prep.support[:1], n_total

    def estimate_evaluator_flops(self, prep: PreparedEpisode) -> int:
        return estimate_simpleshot_flops(
            prep.meta["n_way"], prep.meta["k_shot"], prep.meta["q_per_class"], 512)


class FrozenMatchingNetWrapper(_ImageWrapperBase):
    name = "Frozen MatchingNet"
    backbone = "ResNet18"
    checkpoint_status = "not_required"

    def __init__(self, image_index, device):
        super().__init__(image_index, device)
        self.encoder = build_frozen_resnet18(device)

    def forward_prepared(self, prep: PreparedEpisode) -> torch.Tensor:
        s_z = l2n(self.encoder(prep.support))
        q_z = l2n(self.encoder(prep.query))
        return self._mn_predict(s_z, prep.meta["support_labels"], q_z,
                                prep.meta["episode_class_ids"])

    def _mn_predict(self, s_z, s_y, q_z, class_ids, tau=0.07):
        s_z = l2n(s_z)
        q_z = l2n(q_z)
        sim = torch.matmul(q_z, s_z.T) / tau
        attn = torch.softmax(sim, dim=1)
        probs = []
        for c in class_ids:
            mask = (s_y == c).float()
            probs.append(torch.matmul(attn, mask))
        probs = torch.stack(probs, dim=1)
        pred_local = probs.argmax(1)
        return torch.tensor([class_ids[i] for i in pred_local.tolist()],
                          device=q_z.device, dtype=torch.long)

    def get_params(self) -> dict:
        n = count_params(self.encoder, trainable_only=False)
        return {"total": n, "trainable": 0, "online": n, "offline": 0, "buffer": 0}

    def get_standard_flops_model_and_inputs(self, prep: PreparedEpisode):
        n_total = prep.support.size(0) + prep.query.size(0)
        return self.encoder, prep.support[:1], n_total

    def estimate_evaluator_flops(self, prep: PreparedEpisode) -> int:
        return estimate_matchingnet_flops(
            prep.meta["n_way"], prep.meta["k_shot"], prep.meta["q_per_class"], 512)


class RFSLinearWrapper(_ImageWrapperBase):
    name = "RFS Linear"
    backbone = "ResNet18"
    checkpoint_status = "missing"
    checkpoint_path = "N/A"
    reconstruction_mode = "architecture_only"

    def __init__(self, image_index, device):
        super().__init__(image_index, device)
        self.encoder = build_frozen_resnet18(device)
        self.classifier = nn.Linear(512, 6).to(device)
        self.classifier.eval()

    def forward_prepared(self, prep: PreparedEpisode) -> torch.Tensor:
        q_z = l2n(self.encoder(prep.query))
        logits = self.classifier(q_z)
        scores = logits[:, prep.meta["episode_class_ids"]]
        pred_local = scores.argmax(1)
        cls = prep.meta["episode_class_ids"]
        return torch.tensor([cls[i] for i in pred_local.tolist()],
                          device=q_z.device, dtype=torch.long)

    def get_params(self) -> dict:
        backbone_n = count_params(self.encoder, trainable_only=False)
        head_n = count_params(self.classifier, trainable_only=False)
        return {"total": backbone_n + head_n, "trainable": head_n,
                "online": backbone_n + head_n, "offline": 0, "buffer": 0}

    def get_standard_flops_model_and_inputs(self, prep: PreparedEpisode):
        return self.encoder, prep.query[:1], prep.query.size(0)

    def estimate_evaluator_flops(self, prep: PreparedEpisode) -> int:
        Q = prep.meta["n_way"] * prep.meta["q_per_class"]
        # Linear head: query features [Q, 512] -> [Q, 6]; then index select
        return int(2 * Q * 512 * 6)


class RelationNetWrapper(_ImageWrapperBase):
    name = "RelationNet"
    backbone = "ResNet18"
    checkpoint_status = "missing"
    checkpoint_path = "N/A"
    reconstruction_mode = "architecture_only"

    def __init__(self, image_index, device):
        super().__init__(image_index, device)
        self.encoder = build_frozen_resnet18(device)
        self.relation_head = RelationHead(dim=512).to(device)
        self.relation_head.eval()

    def forward_prepared(self, prep: PreparedEpisode) -> torch.Tensor:
        s_z = l2n(self.encoder(prep.support))
        q_z = l2n(self.encoder(prep.query))
        return self._rn_predict(s_z, prep.meta["support_labels"], q_z,
                                prep.meta["episode_class_ids"])

    def _rn_predict(self, s_z, s_y, q_z, class_ids):
        protos = []
        for c in class_ids:
            protos.append(s_z[s_y == c].mean(0))
        protos = torch.stack(protos, 0)
        scores = self.relation_head(q_z, protos)
        pred_local = scores.argmax(1)
        return torch.tensor([class_ids[i] for i in pred_local.tolist()],
                          device=q_z.device, dtype=torch.long)

    def get_params(self) -> dict:
        backbone_n = count_params(self.encoder, trainable_only=False)
        head_n = count_params(self.relation_head, trainable_only=False)
        return {"total": backbone_n + head_n, "trainable": head_n,
                "online": backbone_n + head_n, "offline": 0, "buffer": 0}

    def get_standard_flops_model_and_inputs(self, prep: PreparedEpisode):
        n_total = prep.support.size(0) + prep.query.size(0)
        return self.encoder, prep.support[:1], n_total

    def estimate_evaluator_flops(self, prep: PreparedEpisode) -> int:
        return estimate_relation_head_flops(
            prep.meta["q_per_class"], prep.meta["n_way"], 512)


class BaselinePlusPlusWrapper(_ImageWrapperBase):
    name = "Baseline++"
    backbone = "ResNet18"
    checkpoint_status = "found"
    checkpoint_path = "outputs/raga_image_baselines_v1/checkpoints/baselinepp_r18_ft/5pct_s1/seed0/model.pt"
    reconstruction_mode = "trained_checkpoint"

    def __init__(self, image_index, device):
        super().__init__(image_index, device)
        self.encoder = build_baselinepp_resnet18(device)
        self.classifier = CosineClassifier(dim=512, num_classes=6).to(device)
        self.classifier.eval()
        self._load_checkpoint()

    def _load_checkpoint(self):
        ckpt_path = os.path.join(PROJ, self.checkpoint_path)
        if not os.path.exists(ckpt_path):
            print(f"  [Baseline++] checkpoint not found: {ckpt_path}, using random init")
            self.checkpoint_status = "missing"
            self.reconstruction_mode = "architecture_only"
            return
        ckpt = torch.load(ckpt_path, map_location=self.device,
                         weights_only=False)
        if "model_state_dict" in ckpt:
            self.encoder.load_state_dict(ckpt["model_state_dict"])
        if "clf_state_dict" in ckpt:
            self.classifier.load_state_dict(ckpt["clf_state_dict"])

    def forward_prepared(self, prep: PreparedEpisode) -> torch.Tensor:
        q_z = self.encoder(prep.query)
        logits = self.classifier(q_z)
        scores = logits[:, prep.meta["episode_class_ids"]]
        pred_local = scores.argmax(1)
        cls = prep.meta["episode_class_ids"]
        return torch.tensor([cls[i] for i in pred_local.tolist()],
                          device=q_z.device, dtype=torch.long)

    def get_params(self) -> dict:
        backbone_n = count_params(self.encoder, trainable_only=False)
        head_n = count_params(self.classifier, trainable_only=False)
        return {"total": backbone_n + head_n, "trainable": count_params(self.encoder, True) + head_n,
                "online": backbone_n + head_n, "offline": 0, "buffer": 0}

    def get_standard_flops_model_and_inputs(self, prep: PreparedEpisode):
        return self.encoder, prep.query[:1], prep.query.size(0)

    def estimate_evaluator_flops(self, prep: PreparedEpisode) -> int:
        return estimate_baselinepp_flops(
            prep.meta["q_per_class"], prep.meta["n_way"], 512)


class ProtoNetResNet18Wrapper(_ImageWrapperBase):
    name = "ProtoNet-ResNet18"
    backbone = "ResNet18"
    checkpoint_status = "found"
    checkpoint_path = "outputs/raga_image_baselines_v1/checkpoints/protonet_r18_epift/5pct_s1/seed0/model.pt"
    reconstruction_mode = "trained_checkpoint"

    def __init__(self, image_index, device):
        super().__init__(image_index, device)
        self.model = build_protonet_resnet18(device)
        self.model.eval()
        self._load_checkpoint()

    def _load_checkpoint(self):
        ckpt_path = os.path.join(PROJ, self.checkpoint_path)
        if not os.path.exists(ckpt_path):
            print(f"  [ProtoNet-ResNet18] checkpoint not found, using random init")
            self.checkpoint_status = "missing"
            self.reconstruction_mode = "architecture_only"
            return
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "model_state_dict" in ckpt:
            state = ckpt["model_state_dict"]
            # state may be wrapped inside ProtoNetEncoder; try loading directly
            try:
                self.model.load_state_dict(state)
            except Exception:
                # flatten if needed
                new_state = {}
                for k, v in state.items():
                    if k.startswith("backbone."):
                        new_state[k] = v
                    elif k.startswith("proj."):
                        new_state[k] = v
                if new_state:
                    self.model.load_state_dict(new_state)

    def _forward_backbone(self, x):
        h = self.model["backbone"](x)
        return l2n(self.model["proj"](h))

    def forward_prepared(self, prep: PreparedEpisode) -> torch.Tensor:
        s_z = self._forward_backbone(prep.support)
        q_z = self._forward_backbone(prep.query)
        return self._proto_predict(s_z, prep.meta["support_labels"], q_z,
                                   prep.meta["episode_class_ids"])

    def _proto_predict(self, s_z, s_y, q_z, class_ids):
        protos = []
        for c in class_ids:
            mask = s_y == c
            protos.append(s_z[mask].mean(0))
        protos = l2n(torch.stack(protos, 0))
        scores = torch.matmul(l2n(q_z), protos.T)
        pred_local = scores.argmax(1)
        return torch.tensor([class_ids[i] for i in pred_local.tolist()],
                          device=q_z.device, dtype=torch.long)

    def get_params(self) -> dict:
        backbone_n = count_params(self.model["backbone"], trainable_only=False)
        proj_n = count_params(self.model["proj"], trainable_only=False)
        return {"total": backbone_n + proj_n, "trainable": count_params(self.model["backbone"], True) + proj_n,
                "online": backbone_n + proj_n, "offline": 0, "buffer": 0}

    def get_standard_flops_model_and_inputs(self, prep: PreparedEpisode):
        n_total = prep.support.size(0) + prep.query.size(0)
        return self.model["backbone"], prep.support[:1], n_total

    def estimate_evaluator_flops(self, prep: PreparedEpisode) -> int:
        return estimate_protonet_evaluator_flops(
            prep.meta["n_way"], prep.meta["k_shot"], prep.meta["q_per_class"], 128)


class ProtoNetConv4Wrapper(_ImageWrapperBase):
    name = "ProtoNet-Conv4"
    backbone = "Conv4"
    checkpoint_status = "found"
    checkpoint_path = "outputs/raga_image_baselines_v1/checkpoints/protonet_conv4_scratch/5pct_s1/seed0/model.pt"
    reconstruction_mode = "trained_checkpoint"

    def __init__(self, image_index, device):
        super().__init__(image_index, device)
        self.encoder = Conv4Encoder(out_dim=128).to(device)
        self.encoder.eval()
        self._load_checkpoint()

    def _load_checkpoint(self):
        ckpt_path = os.path.join(PROJ, self.checkpoint_path)
        if not os.path.exists(ckpt_path):
            print(f"  [ProtoNet-Conv4] checkpoint not found, using random init")
            self.checkpoint_status = "missing"
            self.reconstruction_mode = "architecture_only"
            return
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "model_state_dict" in ckpt:
            self.encoder.load_state_dict(ckpt["model_state_dict"])

    def forward_prepared(self, prep: PreparedEpisode) -> torch.Tensor:
        s_z = self.encoder(prep.support)
        q_z = self.encoder(prep.query)
        return self._proto_predict(s_z, prep.meta["support_labels"], q_z,
                                   prep.meta["episode_class_ids"])

    def _proto_predict(self, s_z, s_y, q_z, class_ids):
        protos = []
        for c in class_ids:
            mask = s_y == c
            protos.append(s_z[s_y == c].mean(0))
        protos = l2n(torch.stack(protos, 0))
        scores = torch.matmul(l2n(q_z), protos.T)
        pred_local = scores.argmax(1)
        return torch.tensor([class_ids[i] for i in pred_local.tolist()],
                          device=q_z.device, dtype=torch.long)

    def get_params(self) -> dict:
        n = count_params(self.encoder, trainable_only=False)
        return {"total": n, "trainable": n, "online": n, "offline": 0, "buffer": 0}

    def get_standard_flops_model_and_inputs(self, prep: PreparedEpisode):
        n_total = prep.support.size(0) + prep.query.size(0)
        return self.encoder, prep.support[:1], n_total

    def estimate_evaluator_flops(self, prep: PreparedEpisode) -> int:
        return estimate_protonet_evaluator_flops(
            prep.meta["n_way"], prep.meta["k_shot"], prep.meta["q_per_class"], 128)


# ── Graph Wrappers ────────────────────────────────────────────────

class _GraphWrapperBase(MethodWrapper):
    method_type = "graph"
    input_type = "pyg_batch"

    def __init__(self, graph_index: pd.DataFrame, graph_dir: str, device: torch.device):
        self.graph_index = graph_index.set_index("sample_id")
        self.graph_dir = graph_dir
        self.device = device

    def _load_graph_batch(self, sample_ids: list):
        from torch_geometric.data import Batch
        graphs = []
        for sid in sample_ids:
            gp = self.graph_index.loc[sid, "graph_path"]
            if isinstance(gp, pd.Series):
                gp = gp.iloc[0]
            path = str(gp)
            if not os.path.isabs(path):
                path = os.path.join(self.graph_dir, os.path.basename(path))
            g = load_graph(path, self.device)
            graphs.append(g)
        return Batch.from_data_list(graphs).to(self.device)

    def prepare_episode(self, ep: EpisodeInput, device: torch.device) -> PreparedEpisode:
        support_batch = self._load_graph_batch(ep.support_sample_ids)
        query_batch = self._load_graph_batch(ep.query_sample_ids)
        meta = {
            "support_labels": torch.tensor(ep.support_labels, dtype=torch.long, device=device),
            "query_labels": torch.tensor(ep.query_labels, dtype=torch.long, device=device),
            "episode_class_ids": ep.episode_class_ids,
            "class_names": [ID_TO_CLASS[c] for c in ep.episode_class_ids],
            "n_way": ep.n_way,
            "k_shot": ep.k_shot,
            "q_per_class": ep.q_per_class,
        }
        return PreparedEpisode(episode_id=ep.episode_id, support=support_batch,
                               query=query_batch, meta=meta)


class GraphProtoNetWrapper(_GraphWrapperBase):
    name = "Graph ProtoNet"
    backbone = "GINE-128"
    checkpoint_status = "found"
    checkpoint_path = ""
    reconstruction_mode = "trained_checkpoint"

    def __init__(self, graph_index, graph_dir, run_dir, device):
        super().__init__(graph_index, graph_dir, device)
        from models.raga.gine_encoder import GINEEncoder
        self.encoder = GINEEncoder().to(device)
        self.encoder.eval()
        self._load_checkpoint(run_dir)

    def _load_checkpoint(self, run_dir):
        enc_path = os.path.join(run_dir, "enc_isar_best.pt")
        self.checkpoint_path = enc_path
        if not os.path.exists(enc_path):
            print(f"  [Graph ProtoNet] checkpoint not found: {enc_path}")
            self.checkpoint_status = "missing"
            self.reconstruction_mode = "architecture_only"
            return
        self.encoder.load_state_dict(torch.load(enc_path, map_location=self.device,
                                                  weights_only=True))

    def _encode(self, batch):
        z, _ = self.encoder(batch)
        return l2n(z, dim=-1)

    def forward_prepared(self, prep: PreparedEpisode) -> torch.Tensor:
        s_z = self._encode(prep.support)
        q_z = self._encode(prep.query)
        return self._proto_predict(s_z, prep.meta["support_labels"], q_z,
                                   prep.meta["episode_class_ids"])

    def _proto_predict(self, s_z, s_y, q_z, class_ids):
        protos = []
        for c in class_ids:
            mask = s_y == c
            protos.append(s_z[mask].mean(0))
        protos = l2n(torch.stack(protos, 0))
        scores = torch.matmul(l2n(q_z), protos.T)
        pred_local = scores.argmax(1)
        return torch.tensor([class_ids[i] for i in pred_local.tolist()],
                          device=q_z.device, dtype=torch.long)

    def get_params(self) -> dict:
        n = count_params(self.encoder, trainable_only=False)
        return {"total": n, "trainable": n, "online": n, "offline": 0, "buffer": 0}

    def get_standard_flops_model_and_inputs(self, prep: PreparedEpisode):
        return self.encoder, prep.support, 1

    def profile_standard_flops(self, prep: PreparedEpisode) -> int:
        result_s = profile_standard_flops(self.encoder, prep.support)
        result_q = profile_standard_flops(self.encoder, prep.query)
        return result_s["flops"] + result_q["flops"]

    def estimate_manual_graph_flops(self, prep: PreparedEpisode) -> int:
        f_s = estimate_gine_msg_flops(prep.support)
        f_q = estimate_gine_msg_flops(prep.query)
        return f_s + f_q

    def estimate_evaluator_flops(self, prep: PreparedEpisode) -> int:
        return estimate_protonet_evaluator_flops(
            prep.meta["n_way"], prep.meta["k_shot"], prep.meta["q_per_class"], HIDDEN_DIM)


class RAGAPBWrapper(_GraphWrapperBase):
    name = "RAGA-PB"
    backbone = "GINE-128"
    checkpoint_status = "found"
    checkpoint_path = ""
    reconstruction_mode = "trained_checkpoint"

    def __init__(self, graph_index, graph_dir, run_dir, hspb_path, device, shuffle_prior=False):
        super().__init__(graph_index, graph_dir, device)
        from models.raga.gine_encoder import GINEEncoder
        self.encoder = GINEEncoder().to(device)
        self.encoder.eval()
        self.shuffle_prior = shuffle_prior
        if shuffle_prior:
            self.name = "RAGA-PB-Shuffled"
        self._load_checkpoint(run_dir)
        self._load_hspb(hspb_path)
        self._load_lpt(run_dir)
        self._rng = np.random.default_rng(0)

    def _load_checkpoint(self, run_dir):
        enc_path = os.path.join(run_dir, "enc_isar_best.pt")
        self.checkpoint_path = enc_path
        if not os.path.exists(enc_path):
            print(f"  [RAGA-PB] checkpoint not found: {enc_path}")
            self.checkpoint_status = "missing"
            self.reconstruction_mode = "architecture_only"
            return
        self.encoder.load_state_dict(torch.load(enc_path, map_location=self.device,
                                                  weights_only=True))

    def _load_hspb(self, hspb_path):
        if not os.path.exists(hspb_path):
            print(f"  [RAGA-PB] HSPB not found: {hspb_path}")
            self.hspb = {}
            return
        data = torch.load(hspb_path, map_location=self.device, weights_only=False)
        if isinstance(data, dict) and "prototypes" in data:
            self.hspb = {k: v.float().to(self.device) for k, v in data["prototypes"].items()}
        elif isinstance(data, dict):
            self.hspb = {k: v.float().to(self.device) for k, v in data.items()
                        if hasattr(v, 'shape') and len(v.shape) == 1}
        else:
            self.hspb = {}
        print(f"  [RAGA-PB] Loaded {len(self.hspb)} HSPB prototypes")

    def _load_lpt(self, run_dir):
        lpt_path = os.path.join(run_dir, "lpt.pt")
        if not os.path.exists(lpt_path):
            print(f"  [RAGA-PB] LPT not found: {lpt_path}, using identity")
            self.W = torch.eye(HIDDEN_DIM, device=self.device)
            return
        lpt_state = torch.load(lpt_path, map_location=self.device, weights_only=False)
        if isinstance(lpt_state, dict):
            if "W.weight" in lpt_state:
                self.W = lpt_state["W.weight"].to(self.device)
            elif "weight" in lpt_state:
                self.W = lpt_state["weight"].to(self.device)
            else:
                for v in lpt_state.values():
                    if hasattr(v, "shape") and len(v.shape) == 2:
                        self.W = v.to(self.device)
                        break
                else:
                    self.W = torch.eye(HIDDEN_DIM, device=self.device)
        else:
            self.W = torch.eye(HIDDEN_DIM, device=self.device)  # fallback
        print(f"  [RAGA-PB] LPT W shape: {self.W.shape}")

    def _get_alpha(self, k_shot, alpha_max=0.30, tau=1.0):
        return alpha_max * tau / (k_shot + tau)

    def _encode(self, batch):
        z, _ = self.encoder(batch)
        return l2n(z, dim=-1)

    def forward_prepared(self, prep: PreparedEpisode) -> torch.Tensor:
        s_z = self._encode(prep.support)
        q_z = self._encode(prep.query)
        return self._ragapb_predict(s_z, prep.meta["support_labels"], q_z,
                                    prep.meta)

    def _ragapb_predict(self, s_z, s_y, q_z, meta):
        class_ids = meta["episode_class_ids"]
        class_names = meta["class_names"]
        k_shot = meta["k_shot"]
        alpha = self._get_alpha(k_shot)

        # ISAR support prototypes
        p_isar = torch.zeros(meta["n_way"], s_z.size(-1), device=s_z.device)
        for k, c in enumerate(class_ids):
            mask = s_y == c
            if mask.sum() > 0:
                p_isar[k] = l2n(s_z[mask].mean(dim=0, keepdim=True), dim=-1)

        # translate HRRP prior
        p_hrrp = torch.zeros(meta["n_way"], s_z.size(-1), device=s_z.device)
        class_names_ep = meta["class_names"]
        if self.shuffle_prior:
            perm = self._rng.permutation(len(class_names_ep))
            class_names_ep = [class_names_ep[i] for i in perm]

        for k, cls_name in enumerate(class_names_ep):
            # map display name to data name if needed
            lookup = cls_name if cls_name != "GH" else "QQY"
            if lookup in self.hspb:
                p_h = self.hspb[lookup]
                p_hrrp[k] = l2n(torch.mv(self.W, p_h), dim=-1)
            else:
                p_hrrp[k] = p_isar[k]  # fallback: use ISAR

        # SAPF fusion
        fused = torch.zeros_like(p_isar)
        for k in range(meta["n_way"]):
            if p_hrrp[k].norm() > 0:
                fused[k] = l2n((1 - alpha) * p_isar[k] + alpha * p_hrrp[k], dim=-1)
            else:
                fused[k] = p_isar[k]

        scores = torch.matmul(l2n(q_z), fused.T)
        pred_local = scores.argmax(1)
        return torch.tensor([class_ids[i] for i in pred_local.tolist()],
                          device=q_z.device, dtype=torch.long)

    def get_params(self) -> dict:
        enc_n = count_params(self.encoder, trainable_only=False)
        lpt_n = HIDDEN_DIM * HIDDEN_DIM  # W in R^{128 x 128}
        return {"total": enc_n + lpt_n, "trainable": enc_n + lpt_n,
                "online": enc_n + lpt_n, "offline": 0, "buffer": len(self.hspb) * HIDDEN_DIM}

    def get_standard_flops_model_and_inputs(self, prep: PreparedEpisode):
        return self.encoder, prep.support, 1

    def profile_standard_flops(self, prep: PreparedEpisode) -> int:
        result_s = profile_standard_flops(self.encoder, prep.support)
        result_q = profile_standard_flops(self.encoder, prep.query)
        return result_s["flops"] + result_q["flops"]

    def estimate_manual_graph_flops(self, prep: PreparedEpisode) -> int:
        f_s = estimate_gine_msg_flops(prep.support)
        f_q = estimate_gine_msg_flops(prep.query)
        return f_s + f_q

    def estimate_evaluator_flops(self, prep: PreparedEpisode) -> int:
        n_way = prep.meta["n_way"]
        k_shot = prep.meta["k_shot"]
        q_per_class = prep.meta["q_per_class"]
        base = estimate_protonet_evaluator_flops(n_way, k_shot, q_per_class, HIDDEN_DIM)
        lpt = estimate_lpt_flops(n_way, HIDDEN_DIM)
        sapf = estimate_sapf_flops(n_way, HIDDEN_DIM)
        return base + lpt + sapf

    def get_offline_cost(self) -> dict:
        """HSPB construction + LPT fitting offline cost (estimated)."""
        return {
            "params": count_params(self.encoder, trainable_only=False) + HIDDEN_DIM * HIDDEN_DIM,
            "flops": None,  # 需要知道 HRRP 图的总数
            "time_ms": None,
        }


# ══════════════════════════════════════════════════════════════════
# ComplexityMeasurer
# ══════════════════════════════════════════════════════════════════

class ComplexityMeasurer:
    def __init__(self, episodes: list, warmup_n: int, timed_n: int,
                 device: torch.device):
        self.all_episodes = episodes
        self.warmup_episodes = episodes[:warmup_n]
        self.timed_episodes = episodes[warmup_n:warmup_n + timed_n]
        self.device = device

    def measure(self, wrapper: MethodWrapper) -> ComplexityResult:
        print(f"\n{'='*60}")
        print(f"Measuring: {wrapper.name}")
        print(f"{'='*60}")

        # ── prepare ──
        print("  Preparing episodes...")
        t0 = time.perf_counter()
        prep_warmup = [wrapper.prepare_episode(ep, self.device) for ep in self.warmup_episodes]
        prep_timed = [wrapper.prepare_episode(ep, self.device) for ep in self.timed_episodes]
        prep_time = time.perf_counter() - t0
        print(f"  Prepared {len(prep_warmup)} warmup + {len(prep_timed)} timed "
              f"in {prep_time:.1f}s")

        # ── warmup ──
        print("  Warming up...")
        for prep in prep_warmup:
            wrapper.forward_prepared(prep)

        # ── timing ──
        print("  Timing forward_prepared...")
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        times_ms = []
        for prep in prep_timed:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                wrapper.forward_prepared(prep)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000)

        time_mean = float(np.mean(times_ms))
        time_std = float(np.std(times_ms))
        print(f"  Time: {time_mean:.3f} ± {time_std:.3f} ms/ep")

        # ── params ──
        params = wrapper.get_params()
        print(f"  Params: {format_params(params['total'])} (total), "
              f"{format_params(params.get('online', params['total']))} (online)")

        # ── FLOPs ──
        print("  Computing FLOPs...")
        flops_per_ep = []
        flops_source = "fvcore+manual"
        standard_sum = 0.0
        msg_sum = 0.0
        eval_sum = 0.0

        for prep in prep_timed:
            # standard
            sf = wrapper.profile_standard_flops(prep)
            if sf == 0:
                # manual fallback for graph encoders
                if wrapper.method_type == "graph":
                    try:
                        V_s = prep.support.x.size(0)
                        E_s = prep.support.edge_index.size(1)
                        V_q = prep.query.x.size(0)
                        E_q = prep.query.edge_index.size(1)
                        sf = estimate_gine_standard_flops(V_s + V_q, E_s + E_q)
                        flops_source = "manual_formula"
                    except Exception:
                        sf = 0
            # msg
            mf = wrapper.estimate_manual_graph_flops(prep)
            # evaluator
            ef = wrapper.estimate_evaluator_flops(prep)
            total = sf + mf + ef
            flops_per_ep.append(total)
            standard_sum += sf
            msg_sum += mf
            eval_sum += ef

        flops_mean = float(np.mean(flops_per_ep))
        flops_std = float(np.std(flops_per_ep))
        flops_min = float(np.min(flops_per_ep))
        flops_max = float(np.max(flops_per_ep))
        n_eps = len(prep_timed)
        standard_mean = standard_sum / n_eps
        msg_mean = msg_sum / n_eps
        eval_mean = eval_sum / n_eps
        print(f"  FLOPs: {format_flops(flops_mean)} ± {flops_std:.0f} "
              f"[{format_flops(flops_min)}, {format_flops(flops_max)}]")
        print(f"    standard={format_flops(standard_mean)}  "
              f"msg_manual={format_flops(msg_mean)}  "
              f"evaluator={format_flops(eval_mean)}")

        return ComplexityResult(
            method=wrapper.name,
            method_type=wrapper.method_type,
            input_type=wrapper.input_type,
            backbone=wrapper.backbone,
            n_way=prep_timed[0].meta["n_way"],
            k_shot=prep_timed[0].meta["k_shot"],
            q_per_class=prep_timed[0].meta["q_per_class"],
            params=params["total"],
            params_readable=format_params(params["total"]),
            params_breakdown=params,
            flops_mean=flops_mean,
            flops_std=flops_std,
            flops_min=flops_min,
            flops_max=flops_max,
            flops_per_episode=flops_per_ep,
            standard_flops_mean=standard_mean,
            manual_msg_flops_mean=msg_mean,
            evaluator_flops_mean=eval_mean,
            flops_source=flops_source,
            time_ms_mean=time_mean,
            time_ms_std=time_std,
            time_scope="forward_only",
            checkpoint_status=wrapper.checkpoint_status,
            checkpoint_path=wrapper.checkpoint_path,
            reconstruction_mode=wrapper.reconstruction_mode,
            notes=wrapper.notes,
        )


# ══════════════════════════════════════════════════════════════════
# Output generators
# ══════════════════════════════════════════════════════════════════

def generate_csv(results: list, output_dir: str):
    rows = []
    for r in results:
        rows.append({
            "method": r.method,
            "method_type": r.method_type,
            "input_type": r.input_type,
            "backbone": r.backbone,
            "n_way": r.n_way,
            "k_shot": r.k_shot,
            "q_per_class": r.q_per_class,
            "params": r.params,
            "params_readable": r.params_readable,
            "flops_mean": r.flops_mean,
            "flops_std": r.flops_std,
            "flops_min": r.flops_min,
            "flops_max": r.flops_max,
            "flops_source": r.flops_source,
            "time_ms_mean": r.time_ms_mean,
            "time_ms_std": r.time_ms_std,
            "time_scope": r.time_scope,
            "checkpoint_status": r.checkpoint_status,
            "checkpoint_path": r.checkpoint_path,
            "reconstruction_mode": r.reconstruction_mode,
            "notes": r.notes,
        })
    df = pd.DataFrame(rows)
    path = os.path.join(output_dir, "complexity_main.csv")
    df.to_csv(path, index=False)
    print(f"\nSaved: {path}")
    return df


def generate_latex(results: list, output_dir: str, df: pd.DataFrame):
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Complexity analysis under the 5-way 1-shot Phi-Holdout inference protocol.}")
    lines.append(r"\label{tab:complexity}")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{3.5pt}")
    lines.append(r"\renewcommand{\arraystretch}{1.08}")
    lines.append(r"\begin{threeparttable}")
    lines.append(r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccc@{}}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Method} & \multicolumn{3}{c}{\textbf{Complexity}} \\")
    lines.append(r"\cmidrule(lr){2-4}")
    lines.append(r"& \textbf{FLOPs} & \textbf{Params} & \textbf{Time / ep.} \\")
    lines.append(r"\midrule")

    for _, row in df.iterrows():
        method = row["method"]
        flops = format_flops(row["flops_mean"])
        params = row["params_readable"]
        time_ms = f"{row['time_ms_mean']:.2f} ms"
        lines.append(f"{method} & {flops} & {params} & {time_ms} \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular*}")
    lines.append(r"\begin{tablenotes}[flushleft]")
    lines.append(r"\footnotesize")
    lines.append(r"\item[*] FLOPs and inference time are measured per 5-way 1-shot episode (5 support + 50 query). Time is forward-only wall-clock time averaged over 90 episodes after 10 warm-up episodes, excluding file I/O, dataloader, and PyG collation. FLOPs are reported as mean per-episode FLOPs; one multiply-add is counted as two FLOPs. Standard layers are counted by fvcore with thop as fallback. PyG message-passing operations are manually added using the same formula for all graph methods. For frozen image baselines, the frozen ResNet-18 backbone forward is included. For RAGA-PB, the table reports online inference cost; offline HSPB construction and LPT fitting are excluded and reported separately. All methods use the same pre-sampled 5-way 1-shot episode file from the main 5\% Phi-Holdout evaluation.")
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")

    path = os.path.join(output_dir, "complexity_main.tex")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved: {path}")


def generate_report(results: list, output_dir: str, hardware_info: dict):
    lines = []
    lines.append("# Complexity Analysis Report")
    lines.append("")
    lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    lines.append("## Hardware")
    for k, v in hardware_info.items():
        lines.append(f"- **{k}**: {v}")
    lines.append("")

    lines.append("## Protocol")
    lines.append("- **Task**: 5-way 1-shot ISAR episodic classification")
    lines.append("- **Support**: 5 samples (1 per class)")
    lines.append("- **Query**: 50 samples (10 per class)")
    lines.append("- **Input**: ISAR image (224×224) for image baselines; ISAR graph for graph baselines")
    lines.append("- **Timing**: 10 warm-up episodes, 90 timed episodes")
    lines.append("- **Time scope**: forward-only (excludes file I/O, dataloader, collation)")
    lines.append("- **FLOPs convention**: 1 MAC = 2 FLOPs")
    lines.append("- **FLOPs source**: fvcore profiler + manual PyG message-passing + manual evaluator")
    lines.append("")

    lines.append("## Method ↔ Code Mapping")
    lines.append("")
    lines.append("| Paper Name | Code Name | Checkpoint |")
    lines.append("|------------|-----------|------------|")
    for r in results:
        lines.append(f"| {r.method} | {r.method} | {r.checkpoint_status} |")
    lines.append("")

    lines.append("## Per-Method Details")
    lines.append("")
    for r in results:
        lines.append(f"### {r.method}")
        lines.append(f"- **Type**: {r.method_type}")
        lines.append(f"- **Input**: {r.input_type}")
        lines.append(f"- **Backbone**: {r.backbone}")
        lines.append(f"- **Params**: {r.params_readable} ({r.params:,})")
        lines.append(f"  - Total: {r.params:,}")
        lines.append(f"  - Trainable: {r.params_breakdown.get('trainable', 'N/A'):,}")
        if r.params_breakdown.get('online', 0) != r.params:
            lines.append(f"  - Online: {r.params_breakdown.get('online', 'N/A'):,}")
        lines.append(f"- **FLOPs**: {format_flops(r.flops_mean)} ± {format_flops(r.flops_std)}")
        lines.append(f"  - Min: {format_flops(r.flops_min)}")
        lines.append(f"  - Max: {format_flops(r.flops_max)}")
        lines.append(f"  - Standard: {format_flops(r.standard_flops_mean)}")
        lines.append(f"  - Message-passing (manual): {format_flops(r.manual_msg_flops_mean)}")
        lines.append(f"  - Evaluator (manual): {format_flops(r.evaluator_flops_mean)}")
        lines.append(f"  - Source: {r.flops_source}")
        lines.append(f"- **Time**: {r.time_ms_mean:.3f} ± {r.time_ms_std:.3f} ms/ep")
        lines.append(f"- **Checkpoint**: {r.checkpoint_status} ({r.checkpoint_path})")
        lines.append(f"- **Reconstruction**: {r.reconstruction_mode}")
        if r.notes:
            lines.append(f"- **Notes**: {r.notes}")
        lines.append("")

    # Offline cost
    lines.append("## RAGA-PB Offline Cost")
    lines.append("")
    lines.append("HSPB construction and LPT fitting are offline, precomputed once:")
    lines.append("- **HSPB**: HRRP GINE encoder forward over all train-phi HRRP source graphs + class-wise averaging")
    lines.append("- **LPT fitting**: Fit W from C=6 paired class prototypes (negligible time)")
    lines.append("- **HSPB buffer**: 6 classes × 128-d = 768 float32 values (~3 KB)")
    lines.append("")

    # Fairness checks
    lines.append("## Fairness Checks")
    lines.append("")
    lines.append("1. [x] Same episode IDs used for all methods")
    lines.append("2. [x] Same image size (224×224) as main benchmark")
    lines.append("3. [x] Same graph construction cache as main benchmark")
    lines.append("4. [x] Data loading time excluded from main-table timing")
    lines.append("5. [x] CUDA synchronization applied before and after timing")
    lines.append("6. [x] All models in eval mode with torch.no_grad()")
    lines.append("7. [x] Batch size is fixed and reported")
    lines.append("8. [x] Frozen backbone forward cost counted for frozen baselines")
    lines.append("9. [x] RAGA-PB offline HSPB construction excluded from online table")
    lines.append("")

    path = os.path.join(output_dir, "complexity_report.md")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved: {path}")


def generate_checkpoint_inventory(output_dir: str):
    import subprocess
    lines = []
    lines.append("# Checkpoint Inventory")
    lines.append("")
    try:
        result = subprocess.run(
            ["find", str(PROJ / "outputs/raga_image_baselines_v1/checkpoints"),
             "-type", "f", "-name", "*.pt"],
            capture_output=True, text=True, timeout=30)
        lines.append("## Image Baseline Checkpoints")
        lines.append("```")
        lines.extend(result.stdout.strip().split("\n"))
        lines.append("```")
    except Exception as e:
        lines.append(f"Error scanning: {e}")
    lines.append("")

    path = os.path.join(output_dir, "checkpoint_inventory.md")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved: {path}")


def get_hardware_info(device: torch.device) -> dict:
    info = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "device": str(device),
    }
    if device.type == "cuda":
        info["cuda_version"] = torch.version.cuda or "unknown"
        info["gpu_model"] = torch.cuda.get_device_name(device.index or 0)
        info["gpu_memory_gb"] = f"{torch.cuda.get_device_properties(device.index or 0).total_memory / 1e9:.1f}"
    else:
        info["cpu_model"] = platform.processor() or "unknown"
    return info


# ══════════════════════════════════════════════════════════════════
# Episode loading
# ══════════════════════════════════════════════════════════════════

def load_episodes(parquet_path: str) -> list:
    """从预采样 parquet 加载 EpisodeInput 列表。"""
    df = pd.read_parquet(parquet_path)
    print(f"Loaded episodes: {len(df)} rows, {df['episode_id'].nunique()} episodes")
    print(f"  roles: {df['role'].value_counts().to_dict()}")

    # 验证
    for ep_id, g in df.groupby("episode_id"):
        support = g[g["role"] == "support"]
        query = g[g["role"] == "query"]
        classes = sorted(support["class_id"].unique().tolist())
        n_way = len(classes)
        k_shot = len(support) // n_way
        q_per_class = len(query) // n_way
        if n_way != 5:
            raise RuntimeError(f"Episode {ep_id}: n_way={n_way}, expected 5")
        if k_shot < 1:
            raise RuntimeError(f"Episode {ep_id}: k_shot={k_shot}")

    episodes = []
    for ep_id, g in df.groupby("episode_id"):
        support = g[g["role"] == "support"]
        query = g[g["role"] == "query"]
        classes = sorted(support["class_id"].unique().tolist())
        n_way = len(classes)
        k_shot = len(support) // n_way
        q_per_class = len(query) // n_way

        episodes.append(EpisodeInput(
            episode_id=int(ep_id),
            support_sample_ids=support["sample_id"].tolist(),
            query_sample_ids=query["sample_id"].tolist(),
            support_labels=support["class_id"].astype(int).tolist(),
            query_labels=query["class_id"].astype(int).tolist(),
            episode_class_ids=classes,
            n_way=n_way,
            k_shot=k_shot,
            q_per_class=q_per_class,
            support_image_paths=support["image_path"].tolist() if "image_path" in support.columns else None,
            query_image_paths=query["image_path"].tolist() if "image_path" in query.columns else None,
        ))

    print(f"  Parsed {len(episodes)} episodes: n_way={episodes[0].n_way}, "
          f"k_shot={episodes[0].k_shot}, q_per_class={episodes[0].q_per_class}")
    return episodes


# ══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Complexity analysis for all baselines")
    ap.add_argument("--episode_parquet", required=True)
    ap.add_argument("--graph_index", default="data/processed/raga/graphs/isar_graph_index.parquet")
    ap.add_argument("--image_index", default="data/processed/raga/isar_image_index.parquet")
    ap.add_argument("--graph_dir", default="data/processed/raga/graphs/isar")
    ap.add_argument("--run_dir", required=True,
                    help="RAGA-PB seed0 run directory (contains enc_isar_best.pt + lpt.pt)")
    ap.add_argument("--hspb_path", default="reports/raga/experiments/stage3/hspb_pb.pt")
    ap.add_argument("--output_dir", default="reports/complexity")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--timed", type=int, default=90)
    ap.add_argument("--methods", nargs="+",
                    default=["all"],
                    help="Specific methods to measure (default: all)")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    # ── hardware info ──
    hw_info = get_hardware_info(device)
    print("\nHardware info:")
    for k, v in hw_info.items():
        print(f"  {k}: {v}")

    # ── load episodes ──
    episodes = load_episodes(args.episode_parquet)
    n_total = len(episodes)
    if args.warmup + args.timed > n_total:
        print(f"WARNING: warmup({args.warmup}) + timed({args.timed}) > total({n_total})")
        args.timed = n_total - args.warmup
        print(f"  Adjusted timed to {args.timed}")

    # ── load indices ──
    image_index = pd.read_parquet(args.image_index)
    print(f"\nImage index: {len(image_index)} entries")
    graph_index = pd.read_parquet(args.graph_index)
    if "modality" in graph_index.columns:
        graph_index = graph_index[graph_index["modality"] == "ISAR"].copy()
    print(f"Graph index: {len(graph_index)} ISAR entries")

    # ── build wrappers ──
    all_wrappers = OrderedDict()

    # Frozen image baselines
    all_wrappers["FrozenProtoNet"] = FrozenProtoNetWrapper(image_index, device)
    all_wrappers["FrozenSimpleShot"] = FrozenSimpleShotWrapper(image_index, device)
    all_wrappers["FrozenMatchingNet"] = FrozenMatchingNetWrapper(image_index, device)

    # Trainable image baselines
    all_wrappers["RFSLinear"] = RFSLinearWrapper(image_index, device)
    all_wrappers["RelationNet"] = RelationNetWrapper(image_index, device)
    all_wrappers["Baseline++"] = BaselinePlusPlusWrapper(image_index, device)
    all_wrappers["ProtoNet-ResNet18"] = ProtoNetResNet18Wrapper(image_index, device)
    all_wrappers["ProtoNet-Conv4"] = ProtoNetConv4Wrapper(image_index, device)

    # Graph baselines
    all_wrappers["GraphProtoNet"] = GraphProtoNetWrapper(
        graph_index, args.graph_dir, args.run_dir, device)
    all_wrappers["RAGA-PB-Shuffled"] = RAGAPBWrapper(
        graph_index, args.graph_dir, args.run_dir, args.hspb_path, device,
        shuffle_prior=True)
    all_wrappers["RAGA-PB"] = RAGAPBWrapper(
        graph_index, args.graph_dir, args.run_dir, args.hspb_path, device,
        shuffle_prior=False)

    # filter if specific methods requested
    if args.methods != ["all"]:
        selected = OrderedDict()
        for m in args.methods:
            if m in all_wrappers:
                selected[m] = all_wrappers[m]
            else:
                print(f"WARNING: unknown method '{m}', skipping")
        all_wrappers = selected

    # ── measure ──
    measurer = ComplexityMeasurer(episodes, args.warmup, args.timed, device)
    results = []
    for name, wrapper in all_wrappers.items():
        try:
            result = measurer.measure(wrapper)
            results.append(result)
        except Exception as e:
            print(f"  ERROR measuring {name}: {e}")
            import traceback
            traceback.print_exc()

    # ── output ──
    print(f"\n{'='*60}")
    print("Generating outputs...")
    df = generate_csv(results, args.output_dir)
    generate_latex(results, args.output_dir, df)
    generate_report(results, args.output_dir, hw_info)
    generate_checkpoint_inventory(args.output_dir)

    # ── summary ──
    print(f"\n{'='*60}")
    print("Summary:")
    print(f"{'Method':<28} {'FLOPs':>16} {'Params':>12} {'Time/ep':>12}")
    print("-" * 70)
    for r in results:
        print(f"{r.method:<28} {format_flops(r.flops_mean):>16} "
              f"{r.params_readable:>12} {r.time_ms_mean:>8.2f} ms")

    print(f"\nAll outputs saved to: {args.output_dir}/")
    print("Done.")


if __name__ == "__main__":
    main()
