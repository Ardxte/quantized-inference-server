"""Unit tests for FP16, INT8 (per-tensor/per-channel), and bit-packed INT4 quantization."""

from __future__ import annotations

import numpy as np

from src.quantization import (
    dequantize_tensor,
    evaluate_quantization,
    pack_int4,
    quantize_tensor,
    quantized_linear,
    unpack_int4,
)
from src.schemas import PrecisionMode


def test_pack_and_unpack_int4_roundtrip_even_and_odd() -> None:
    even_vals = np.array([-8, -7, -1, 0, 1, 5, 7, -4], dtype=np.int8)
    packed_even = pack_int4(even_vals)
    assert packed_even.dtype == np.uint8
    assert packed_even.size == 4
    assert np.array_equal(unpack_int4(packed_even, even_vals.size), even_vals)

    odd_vals = np.array([-7, 0, 3, 7, -2], dtype=np.int8)
    packed_odd = pack_int4(odd_vals)
    assert packed_odd.size == 3
    assert np.array_equal(unpack_int4(packed_odd, odd_vals.size), odd_vals)


def test_per_channel_int8_beats_per_tensor_on_heterogeneous_channels() -> None:
    rng = np.random.default_rng(7)
    weights = rng.normal(0.0, 1.0, size=(32, 64)).astype(np.float32)
    # One channel has 25x larger magnitude (common outlier pattern in neural layers).
    weights[0] *= 25.0

    q_tensor = quantize_tensor(weights, PrecisionMode.INT8_PER_TENSOR)
    q_channel = quantize_tensor(weights, PrecisionMode.INT8_PER_CHANNEL)

    m_tensor = evaluate_quantization([weights], [q_tensor])
    m_channel = evaluate_quantization([weights], [q_channel])

    assert m_channel.weight_rmse < m_tensor.weight_rmse
    assert m_channel.cosine_similarity > m_tensor.cosine_similarity
    assert m_channel.memory_reduction_pct > 70.0


def test_int4_group_achieves_high_compression_and_fidelity() -> None:
    rng = np.random.default_rng(123)
    weights = rng.normal(0.0, 0.5, size=(128, 128)).astype(np.float32)

    q4 = quantize_tensor(weights, PrecisionMode.INT4_GROUP, group_size=32)
    metrics = evaluate_quantization([weights], [q4])

    assert metrics.compression_ratio > 6.5
    assert metrics.memory_reduction_pct > 84.0
    assert metrics.cosine_similarity > 0.99


def test_quantized_linear_matches_fp32_closely() -> None:
    rng = np.random.default_rng(99)
    x = rng.normal(0.0, 1.0, size=(8, 64)).astype(np.float32)
    w = rng.normal(0.0, 0.3, size=(32, 64)).astype(np.float32)
    b = rng.normal(0.0, 0.1, size=(32,)).astype(np.float32)

    ref = x @ w.T + b

    for mode, rmse_tol in [
        (PrecisionMode.FP32, 1e-5),
        (PrecisionMode.FP16, 1e-2),
        (PrecisionMode.INT8_PER_CHANNEL, 2e-2),
        (PrecisionMode.INT4_GROUP, 0.30),
    ]:
        qt = quantize_tensor(w, mode)
        out = quantized_linear(x, qt, b)
        deq_ref = x @ dequantize_tensor(qt).T + b
        assert out.shape == ref.shape
        assert np.allclose(out, deq_ref, atol=1e-5)
        rmse = float(np.sqrt(np.mean((out - ref) ** 2)))
        assert rmse < rmse_tol
