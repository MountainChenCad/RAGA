"""Frozen feature cache 查询工具。"""
import torch


class FeatureStore:
    def __init__(self, feature_path, device="cpu"):
        payload = torch.load(feature_path, map_location="cpu", weights_only=False)
        self.payload = payload
        self.features = payload["features"]
        self.sample_ids = payload["sample_ids"]  # list of strings
        self.id_to_idx = {str(sid): i for i, sid in enumerate(self.sample_ids)}
        self.device = device

    def get(self, sample_ids):
        idx = [self.id_to_idx[str(s)] for s in sample_ids]
        z = self.features[idx]
        return z.to(self.device)

    def get_train_mean(self, train_sample_ids):
        z = self.get(train_sample_ids)
        return z.mean(dim=0, keepdim=True)
