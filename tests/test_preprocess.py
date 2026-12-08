"""预处理模块测试"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.data.preprocess import (
    to_real_amplitude, remove_nan_inf, resize_or_pad,
    centroid_align, l2_normalize, log_compress, preprocess_hrrp,
)


def test_to_real_amplitude():
    x = np.array([1 + 2j, 3 + 4j, 0 + 1j])
    result = to_real_amplitude(x)
    assert not np.iscomplexobj(result)
    assert np.allclose(result, [np.sqrt(5), 5, 1])


def test_remove_nan_inf():
    x = np.array([1.0, np.nan, 3.0, np.inf, -np.inf])
    result = remove_nan_inf(x)
    assert not np.any(np.isnan(result))
    assert not np.any(np.isinf(result))
    assert result[0] == 1.0


def test_resize_or_pad():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # downsample
    result = resize_or_pad(x, 3)
    assert len(result) == 3
    # upsample
    result = resize_or_pad(x, 8)
    assert len(result) == 8
    assert result[5] == 0  # pad with zero


def test_centroid_align():
    np.random.seed(42)
    x = np.abs(np.random.randn(300) * 0.1)
    x[100:105] = 1.0  # peak at center
    shifted = np.roll(x, 50)
    aligned = centroid_align(shifted)
    # aligned should be similar to original
    corr = np.correlate(x - x.mean(), aligned - aligned.mean(), mode="full")
    assert corr.max() > 0.5


def test_l2_normalize():
    x = np.array([3.0, 4.0])
    result = l2_normalize(x)
    assert np.allclose(np.linalg.norm(result), 1.0, atol=1e-6)


def test_log_compress():
    x = np.array([0.0, 1.0, 10.0])
    result = log_compress(x, alpha=1.0)
    assert result[0] == 0.0
    assert result[1] > 0


def test_preprocess_hrrp_pipeline():
    np.random.seed(42)
    x = np.abs(np.random.randn(400) * 0.05 + 1j * np.random.randn(400) * 0.05)
    config = {"target_len": 512, "centroid_align": True, "log_compress": True, "l2_normalize": True}
    result = preprocess_hrrp(x, config)
    assert len(result) == 512
    assert result.dtype == np.float32
    assert not np.iscomplexobj(result)
    assert not np.any(np.isnan(result))
    assert np.allclose(np.linalg.norm(result), 1.0, atol=1e-5)
