"""随机种子固定工具"""
import random
import numpy as np
import torch
import os


def set_seed(seed=42, deterministic=False):
    """
    固定所有随机种子。

    参数:
        seed: 随机种子
        deterministic: 是否启用 CUDNN deterministic (会降低速度)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True
