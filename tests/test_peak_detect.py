"""峰检测模块测试"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.data.peak_detect import detect_peaks


def test_detect_peaks_topk():
    np.random.seed(42)
    x = np.abs(np.random.randn(300) * 0.02)
    x[50:53] = 1.0
    x[150:153] = 0.8
    x[250:253] = 0.6

    pos, amp, mask = detect_peaks(x, method="topk", K=60)
    assert len(pos) == 60
    assert mask.sum() == 60  # topk fills all K
    assert 0 <= pos.min() <= pos.max() <= 1.0


def test_detect_peaks_local_max():
    np.random.seed(42)
    x = np.abs(np.random.randn(300) * 0.02)
    x[50:53] = 1.0
    x[150:153] = 0.8

    pos, amp, mask = detect_peaks(x, method="local_max", K=60)
    assert len(pos) == 60
    assert mask.sum() >= 1  # at least some real peaks


def test_detect_peaks_cfar():
    np.random.seed(42)
    x = np.abs(np.random.randn(400) * 0.02)
    x[50:53] = 1.0
    x[200:203] = 0.9

    pos, amp, mask = detect_peaks(x, method="cfar", K=60)
    assert len(pos) == 60


def test_pad_peaks():
    np.random.seed(42)
    x = np.abs(np.random.randn(300))

    for K in [20, 60, 100]:
        pos, amp, mask = detect_peaks(x, method="topk", K=K)
        assert len(pos) == K
        assert len(amp) == K
        assert len(mask) == K
