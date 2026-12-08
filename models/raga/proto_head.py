#!/usr/bin/env python3
"""
Prototype classifier for few-shot episode training.

给定 support/query embeddings，计算原型并分类 query。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProtoClassifier(nn.Module):
    """基于欧氏距离的原型分类器，带可学习温度。"""

    def __init__(self, init_scale=10.0):
        super().__init__()
        # log_scale 参数化：distance / exp(log_scale)
        self.log_scale = nn.Parameter(torch.tensor(init_scale).log())

    def forward(self, z_support, y_support, n_way, z_query=None):
        """
        Args:
          z_support: [n_way * k_shot, D] — support embeddings
          y_support: [n_way * k_shot] — support labels (episode-local, 0..n_way-1)
          n_way: int
          z_query: [n_query, D] or None

        Returns:
          若 z_query 不为 None:
            logits: [n_query, n_way]
            prototypes: [n_way, D]
          若 z_query 为 None:
            仅返回 prototypes
        """
        prototypes = compute_prototypes(z_support, y_support, n_way)
        if z_query is None:
            return prototypes

        # 平方欧氏距离
        # |z_q - c_k|^2 = |z_q|^2 + |c_k|^2 - 2*z_q·c_k
        zq_norm = (z_query ** 2).sum(dim=1, keepdim=True)  # [Q, 1]
        c_norm = (prototypes ** 2).sum(dim=1)                # [n_way]
        dist = zq_norm + c_norm.unsqueeze(0) - 2 * torch.mm(z_query, prototypes.T)

        scale = torch.exp(self.log_scale)
        logits = -dist / scale
        return logits, prototypes


def compute_prototypes(z_support, y_support, n_way):
    """计算每类原型 (均值 embedding)。"""
    prototypes = torch.zeros(n_way, z_support.size(-1), device=z_support.device)
    for k in range(n_way):
        mask = y_support == k
        if mask.sum() > 0:
            prototypes[k] = z_support[mask].mean(dim=0)
    return prototypes


def remap_labels(labels, chosen_classes):
    """
    将原始 class_id 映射到 episode-local labels 0...n_way-1。

    Args:
      labels: [N] — 原始 class_id
      chosen_classes: list of class_id strings (by name) or class_ids in this episode

    Returns:
      remapped: [N] — 0..n_way-1
    """
    # chosen_classes 是 class_name 的 list，需要和 class_id 对应
    mapping = {c: i for i, c in enumerate(chosen_classes)}
    remapped = torch.tensor([mapping[c] for c in labels], dtype=torch.long,
                            device=labels.device if isinstance(labels, torch.Tensor) else None)
    if isinstance(labels, torch.Tensor):
        remapped = remapped.to(labels.device)
    return remapped
