"""共享常量与工具函数。"""
import random
import numpy as np
import torch
import torch.nn.functional as F

CLASS_NAMES = ["EP-3E", "F18", "F22", "F35", "IDF", "QQY"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASS_NAMES)}
ID_TO_CLASS = {i: c for c, i in CLASS_TO_ID.items()}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def l2n(x, dim=-1):
    return F.normalize(x, p=2, dim=dim)


def cosine_scores(q, p, tau=1.0):
    q = l2n(q)
    p = l2n(p)
    return torch.matmul(q, p.T) / tau
