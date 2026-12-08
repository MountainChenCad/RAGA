#!/usr/bin/env python3
"""
GINE Encoder for RAGA HRRP scattering graphs.

3 层 GINE + global node pooling + mean/max pooling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv


class GINEEncoder(nn.Module):
    def __init__(self, node_dim=7, edge_dim=8, hidden_dim=128, embedding_dim=128,
                 num_layers=3, dropout=0.1):
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim if embedding_dim else hidden_dim
        self.num_layers = num_layers

        # 输入投影
        self.node_proj = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # GINE 层
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            edge_nn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(nn=edge_nn, edge_dim=hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)

        # 汇聚投影: [hidden_dim * 3] → embedding_dim
        self.pool_proj = nn.Linear(hidden_dim * 3, self.embedding_dim)

    def forward(self, data):
        """
        data: PyG Batch, with x, edge_index, edge_attr, batch, global_node_idx.

        返回:
          z: [batch_size, embedding_dim] — 图级 embedding
          node_emb: [total_nodes, hidden_dim] — 节点级 embedding (用于后续分析)
        """
        x = data.x  # [N, 7]
        edge_index = data.edge_index
        edge_attr = data.edge_attr  # [E, edge_dim]
        batch = data.batch

        # 投影
        h = self.node_proj(x)  # [N, hidden_dim]
        e = self.edge_proj(edge_attr)  # [E, hidden_dim]

        # GINE 消息传播
        for i in range(self.num_layers):
            h_new = self.convs[i](h, edge_index, e)
            h_new = self.norms[i](h_new)
            h_new = F.relu(h_new)
            h_new = self.dropout(h_new)
            h = h + h_new  # residual

        # 池化: global_node + mean + max
        # PyG batch 时 global_node_idx 只 concat 不自增，需要手动 offset
        global_idx = data.global_node_idx  # [batch_size], per-graph global node index
        batch_size = int(batch.max().item() + 1)
        # 计算每个图的节点起始 offset
        node_counts = torch.bincount(batch, minlength=batch_size)
        node_offset = torch.zeros(batch_size, dtype=torch.long, device=h.device)
        node_offset[1:] = torch.cumsum(node_counts[:-1], dim=0)
        global_pos = global_idx.to(h.device) + node_offset

        h_global = h[global_pos]  # [batch_size, hidden_dim]
        h_dim = h.size(-1)
        h_mean = torch.zeros(batch_size, h_dim, device=h.device)
        h_max = torch.zeros(batch_size, h_dim, device=h.device)
        for b in range(batch_size):
            mask = batch == b
            h_mean[b] = h[mask].mean(dim=0)
            h_max[b] = h[mask].max(dim=0).values

        pooled = torch.cat([h_global, h_mean, h_max], dim=-1)  # [B, hidden_dim*3]
        z = self.pool_proj(pooled)  # [B, embedding_dim]
        return z, h
