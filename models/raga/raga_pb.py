#!/usr/bin/env python3
"""
RAGA-PB: HRRP-Anchored Radar Graph Prototype Bridging.

核心模块:
  HSPB: HRRP Source Prototype Bank — class-level HRRP 原型存储
  CPT:  Cross-modal Prototype Translator — HRRP→ISAR prototype 空间映射
  SAPF: Shot-Adaptive Prototype Fusion — shot-aware prototype 融合
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# HSPB: HRRP Source Prototype Bank
# ============================================================

class HRRPSourcePrototypeBank:
    """class-level HRRP source prototype bank。

    用 HRRP encoder f_H 的 embedding 构建每类的归一化原型。
    只在 train phi 范围内构建。
    """

    def __init__(self):
        self.prototypes = {}       # {class_name: tensor[128]}
        self.class_names = []      # 类别名列表

    def build(self, f_h, hrrp_graph_dir, hrrp_index, device="cuda", batch_size=64):
        """
        Args:
          f_h: frozen HRRP GINE encoder
          hrrp_graph_dir: str — HRRP 图文件目录
          hrrp_index: DataFrame — 需含 class_name, hard_split, phi, sample_id
          device: compute device
          batch_size: 每次加载的图数量，控制内存
        Returns:
          self
        """
        from torch_geometric.loader import DataLoader as PygLoader

        f_h.eval()
        # 只使用 train 的 HRRP 样本 (train phi 0-42° 内)
        train_mask = (hrrp_index["hard_split"].values == "train")
        train_idx = hrrp_index[train_mask]
        classes = sorted(train_idx["class_name"].unique())

        with torch.no_grad():
            for cls_name in classes:
                cls_rows = train_idx[train_idx["class_name"] == cls_name]
                cls_embeds = []
                batch_indices = cls_rows.index.tolist()
                for k in range(0, len(batch_indices), batch_size):
                    batch_idx = batch_indices[k:k+batch_size]
                    graphs = []
                    for i in batch_idx:
                        g = torch.load(
                            os.path.join(hrrp_graph_dir,
                                         f"{hrrp_index.loc[i, 'sample_id']}.pt"),
                            weights_only=False)
                        graphs.append(g.to(device))
                    if not graphs:
                        continue
                    b = next(iter(PygLoader(graphs, batch_size=len(graphs), shuffle=False)))
                    z, _ = f_h(b)
                    z = F.normalize(z, dim=-1)
                    cls_embeds.append(z.cpu())
                if cls_embeds:
                    all_z = torch.cat(cls_embeds, dim=0)
                    proto = F.normalize(all_z.mean(dim=0, keepdim=True), dim=-1)
                    self.prototypes[cls_name] = proto.squeeze(0)
                    self.class_names.append(cls_name)
                print(f"  HSPB {cls_name}: {len(batch_indices)} graphs → prototype")

        self.class_names = sorted(self.class_names)
        print(f"HSPB built: {len(self.prototypes)} classes, "
              f"dim={list(self.prototypes.values())[0].shape[0]}")
        return self

    def get_prototype(self, class_name):
        """返回给定类别的 HRRP prototype tensor [128]"""
        return self.prototypes[class_name]

    def get_all_prototypes(self):
        """返回 (prototypes [n_classes, 128], class_names)"""
        pt_list = [self.prototypes[c] for c in self.class_names]
        return torch.stack(pt_list), self.class_names

    def save(self, path):
        torch.save({"prototypes": self.prototypes, "class_names": self.class_names}, path)

    def load(self, path):
        data = torch.load(path, weights_only=False)
        self.prototypes = data["prototypes"]
        self.class_names = data["class_names"]
        return self


# ============================================================
# CPT: Cross-modal Prototype Translator
# ============================================================

class CrossModalPrototypeTranslator(nn.Module):
    """Residual MLP 将 HRRP prototype 映射到 ISAR prototype 空间。

    T(p_H) = Normalize(p_H + MLP(p_H))
    MLP: 128 → hidden_dim → 128
    W2 zero-initialized 保证初始 T(p) ≈ p。
    """

    def __init__(self, dim=128, hidden_dim=32, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )
        # W2 zero-init: residual starts at identity
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, p_h):
        """p_h: [*, dim] HRRP prototype(s) → translated [*, dim]"""
        delta = self.mlp(p_h)
        return F.normalize(p_h + delta, dim=-1)


def train_cpt(cpt, hspb, f_i, isar_cache, isar_index, device="cuda",
              bootstrap_pairs_per_class=50, hrrp_sample_size=32, isar_sample_size=16,
              epochs=200, lr=1e-3, lambda_reg=0.01):
    """
    训练 CPT：用 train-phi 内的 bootstrap prototype pairs 学习 HRRP→ISAR 映射。

    Args:
      cpt: CrossModalPrototypeTranslator
      hspb: HRRPSourcePrototypeBank (已构建)
      f_i: frozen ISAR GINE encoder
      isar_cache: {df_idx: PyG graph}
      isar_index: DataFrame with class_name, hard_split, phi
      bootstrap_pairs_per_class: 每类 bootstrap 采样轮数
      hrrp_sample_size: 每次 HRRP 子集大小 (用于 HRRP prototype bootstrap)
      isar_sample_size: 每次 ISAR 子集大小
      epochs: CPT 训练轮数
      lr: learning rate
      lambda_reg: residual regularization weight

    Returns:
      trained cpt, losses list
    """
    from torch_geometric.loader import DataLoader as PygLoader

    # 只使用 train phi 的 ISAR 样本
    train_mask = (isar_index["hard_split"].values == "train")
    train_idx = isar_index[train_mask]
    classes = sorted(train_idx["class_name"].unique())

    # 为每个 class 预加载 ISAR embeddings
    f_i.eval()
    isar_embeds = {}  # {class_name: tensor[n_samples, 128]}
    with torch.no_grad():
        for cls_name in classes:
            if cls_name not in hspb.prototypes:
                continue
            cls_rows = train_idx[train_idx["class_name"] == cls_name]
            cls_embeds = []
            batch_indices = cls_rows.index.tolist()
            for k in range(0, len(batch_indices), 64):
                batch_idx = batch_indices[k:k+64]
                graphs = [isar_cache[i].to(device) for i in batch_idx if i in isar_cache]
                if not graphs:
                    continue
                b = next(iter(PygLoader(graphs, batch_size=len(graphs), shuffle=False)))
                z, _ = f_i(b)
                z = F.normalize(z, dim=-1)
                cls_embeds.append(z)
            if cls_embeds:
                isar_embeds[cls_name] = torch.cat(cls_embeds, dim=0)

    # 预加载 HRRP embeddings 用于 bootstrap (在 hspb build 时已计算过，
    # 这里简化：直接用 hspb 的 prototype 作为稳定 anchor)
    # 实际 bootstrap: 用 isar 子集构建不同原型
    available_classes = [c for c in classes if c in isar_embeds and c in hspb.prototypes]

    if not available_classes:
        print("CPT: no overlapping classes between HSPB and ISAR train!")
        return cpt, []

    # 生成 bootstrap prototype pairs
    pairs_h, pairs_i = [], []
    rng = torch.Generator().manual_seed(42)
    for cls_name in available_classes:
        p_h = hspb.prototypes[cls_name].to(device)  # 稳定 HRRP prototype
        z_i_cls = isar_embeds[cls_name]  # [n_isar, 128]
        n_i = z_i_cls.size(0)
        for _ in range(bootstrap_pairs_per_class):
            # ISAR bootstrap: sample subset with replacement
            idx = torch.randint(0, n_i, (min(isar_sample_size, n_i),), generator=rng)
            p_i_bootstrap = F.normalize(z_i_cls[idx].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
            pairs_h.append(p_h)
            pairs_i.append(p_i_bootstrap)

    pairs_h = torch.stack(pairs_h).to(device)   # [n_pairs, 128]
    pairs_i = torch.stack(pairs_i).to(device)
    print(f"CPT training: {len(available_classes)} classes, {len(pairs_h)} bootstrap pairs")

    # 训练
    cpt.train()
    cpt.to(device)
    opt = torch.optim.AdamW(cpt.parameters(), lr=lr, weight_decay=1e-4)
    losses = []

    for epoch in range(epochs):
        opt.zero_grad()
        t_h = cpt(pairs_h)                                   # translated HRRP prototypes
        cos_loss = (1 - F.cosine_similarity(t_h, pairs_i)).mean()
        reg_loss = (t_h - pairs_h).pow(2).sum(dim=-1).mean()  # residual penalty
        loss = cos_loss + lambda_reg * reg_loss
        loss.backward()
        opt.step()
        losses.append(loss.item())

        if (epoch + 1) % 50 == 0:
            print(f"  CPT epoch {epoch+1:3d}: loss={loss.item():.4f} "
                  f"cos={cos_loss.item():.4f} reg={reg_loss.item():.4f}")

    # 最终对齐指标
    cpt.eval()
    with torch.no_grad():
        t_h = cpt(pairs_h)
        final_cos = F.cosine_similarity(t_h, pairs_i).mean().item()
        final_reg = (t_h - pairs_h).pow(2).sum(dim=-1).mean().item()
        print(f"  CPT done: cos={final_cos:.4f} reg={final_reg:.4f}")

    return cpt, losses


# ============================================================
# SAPF: Shot-Adaptive Prototype Fusion
# ============================================================

def compute_fused_prototypes(z_support, y_support, n_way, class_names_ep,
                              cpt, hspb, k_shot, alpha_max=0.3, tau=1.0):
    """
    Shot-aware adaptive prototype fusion.

    p_final[c] = (1 - alpha_c) * p_ISAR[c] + alpha_c * T(p_HRRP[c])

    alpha_c = alpha_max * tau / (k_shot + tau)

    Args:
      z_support: [n_way * k_shot, D] — ISAR support embeddings
      y_support: [n_way * k_shot] — episode-local labels 0..n_way-1
      n_way: int
      class_names_ep: [n_way] — class names for this episode
      cpt: CrossModalPrototypeTranslator
      hspb: HRRPSourcePrototypeBank
      k_shot: shots per class
      alpha_max, tau: shot-aware fusion params

    Returns:
      fused_prototypes: [n_way, D] — calibrated prototypes for classification
      alpha_c: [n_way] — per-class fusion weights
    """
    device = z_support.device

    # ISAR support prototypes (per-class mean of normalized embeddings)
    p_isar = torch.zeros(n_way, z_support.size(-1), device=device)
    for k in range(n_way):
        mask = y_support == k
        if mask.sum() > 0:
            p_isar[k] = F.normalize(z_support[mask].mean(dim=0, keepdim=True), dim=-1)

    # Alpha: shot-aware
    alpha_c_base = alpha_max * tau / (k_shot + tau)
    alpha_c = torch.full((n_way,), alpha_c_base, device=device)

    # HRRP prior: 检索每类的 HRRP prototype 并通过 CPT 翻译
    p_hrrp = torch.zeros(n_way, z_support.size(-1), device=device)
    hrrp_available = torch.zeros(n_way, dtype=torch.bool, device=device)
    for k in range(n_way):
        cls_name = class_names_ep[k]
        if cls_name in hspb.prototypes:
            p_h = hspb.prototypes[cls_name].to(device)
            p_hrrp[k] = cpt(p_h.unsqueeze(0)).squeeze(0)
            hrrp_available[k] = True

    # 融合: 只对 HRRP prior 可用的类做融合
    fused = p_isar.clone()
    for k in range(n_way):
        if hrrp_available[k]:
            fused[k] = F.normalize(
                (1 - alpha_c[k]) * p_isar[k] + alpha_c[k] * p_hrrp[k],
                dim=-1)

    return fused, alpha_c
