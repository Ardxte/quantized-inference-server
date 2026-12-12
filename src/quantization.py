"""Post-training quantization engine: FP32, FP16, INT8 (tensor/channel), and packed INT4."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.schemas import PrecisionMode, QuantizationMetrics


@dataclass(frozen=True)
class QuantizedTensor:
    """Compact quantized tensor representation with exact byte-size accounting."""

    precision: PrecisionMode
    shape: tuple[int, ...]
    data: np.ndarray
    scales: np.ndarray | None = None
    group_size: int = 32

    @property
    def num_elements(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        """Exact memory footprint in bytes including scale metadata."""
        scale_bytes = int(self.scales.nbytes) if self.scales is not None else 0
        return int(self.data.nbytes) + scale_bytes


def quantize_fp32(weights: np.ndarray) -> QuantizedTensor:
    """Store weights in baseline FP32 format."""
    arr = np.ascontiguousarray(weights, dtype=np.float32)
    return QuantizedTensor(
        precision=PrecisionMode.FP32,
        shape=arr.shape,
        data=arr,
        scales=None,
    )


def quantize_fp16(weights: np.ndarray) -> QuantizedTensor:
    """Convert FP32 weights to IEEE-754 FP16 (2x memory compression)."""
    arr = np.ascontiguousarray(weights, dtype=np.float16)
    return QuantizedTensor(
        precision=PrecisionMode.FP16,
        shape=arr.shape,
        data=arr,
        scales=None,
    )


def quantize_int8_per_tensor(weights: np.ndarray) -> QuantizedTensor:
    """Symmetric per-tensor INT8 quantization into [-127, 127]."""
    arr = np.asarray(weights, dtype=np.float32)
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    scale = np.array([max_abs / 127.0 if max_abs > 0.0 else 1.0], dtype=np.float32)
    q = np.clip(np.rint(arr / scale[0]), -127, 127).astype(np.int8)
    return QuantizedTensor(
        precision=PrecisionMode.INT8_PER_TENSOR,
        shape=arr.shape,
        data=np.ascontiguousarray(q),
        scales=scale,
    )


def quantize_int8_per_channel(weights: np.ndarray) -> QuantizedTensor:
    """Symmetric per-output-channel (axis 0) INT8 quantization into [-127, 127]."""
    arr = np.asarray(weights, dtype=np.float32)
    if arr.ndim < 2:
        return quantize_int8_per_tensor(arr)

    flat = arr.reshape(arr.shape[0], -1)
    max_abs = np.max(np.abs(flat), axis=1, keepdims=True)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(flat / scales), -127, 127).astype(np.int8).reshape(arr.shape)
    return QuantizedTensor(
        precision=PrecisionMode.INT8_PER_CHANNEL,
        shape=arr.shape,
        data=np.ascontiguousarray(q),
        scales=np.ascontiguousarray(scales.squeeze(axis=1)),
    )


def pack_int4(q_values: np.ndarray) -> np.ndarray:
    """Bit-pack signed INT4 values in [-8, 7] two-per-byte into uint8."""
    flat = np.asarray(q_values, dtype=np.int8).reshape(-1)
    if flat.size % 2 != 0:
        flat = np.pad(flat, (0, 1), mode="constant", constant_values=0)
    # Shift signed [-8, 7] -> unsigned nibble [0, 15]
    unsigned = (np.clip(flat, -8, 7) + 8).astype(np.uint8)
    hi = unsigned[0::2] << 4
    lo = unsigned[1::2] & 0x0F
    return np.ascontiguousarray(hi | lo, dtype=np.uint8)


def unpack_int4(packed: np.ndarray, num_elements: int) -> np.ndarray:
    """Unpack uint8 byte stream back to signed INT4 values in [-8, 7]."""
    p = np.asarray(packed, dtype=np.uint8).reshape(-1)
    hi = ((p >> 4) & 0x0F).astype(np.int8) - 8
    lo = (p & 0x0F).astype(np.int8) - 8
    interleaved = np.empty(p.size * 2, dtype=np.int8)
    interleaved[0::2] = hi
    interleaved[1::2] = lo
    return interleaved[:num_elements]


def quantize_int4_group(weights: np.ndarray, group_size: int = 32) -> QuantizedTensor:
    """Group-wise symmetric INT4 quantization with true 4-bit nibble packing.

    Similar to GGUF Q4_0: splits flattened weights into groups of `group_size`,
    stores one FP16 scale per group, and packs two INT4 weights into each byte.
    """
    if group_size <= 0:
        raise ValueError("group_size must be positive.")

    arr = np.asarray(weights, dtype=np.float32)
    flat = arr.reshape(-1)
    num_elements = flat.size
    pad_len = (-num_elements) % group_size
    padded = np.pad(flat, (0, pad_len), mode="constant") if pad_len else flat
    groups = padded.reshape(-1, group_size)

    max_abs = np.max(np.abs(groups), axis=1, keepdims=True)
    # Signed 4-bit symmetric range [-7, 7] prevents asymmetric bias around 0.
    scales_f32 = np.where(max_abs > 0.0, max_abs / 7.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(groups / scales_f32), -7, 7).astype(np.int8).reshape(-1)[:num_elements]

    packed = pack_int4(q)
    scales_f16 = np.ascontiguousarray(scales_f32.squeeze(axis=1), dtype=np.float16)
    return QuantizedTensor(
        precision=PrecisionMode.INT4_GROUP,
        shape=arr.shape,
        data=packed,
        scales=scales_f16,
        group_size=group_size,
    )


def quantize_tensor(
    weights: np.ndarray,
    precision: PrecisionMode,
    group_size: int = 32,
) -> QuantizedTensor:
    """Dispatch tensor to the requested precision/quantization scheme."""
    if precision == PrecisionMode.FP32:
        return quantize_fp32(weights)
    if precision == PrecisionMode.FP16:
        return quantize_fp16(weights)
    if precision == PrecisionMode.INT8_PER_TENSOR:
        return quantize_int8_per_tensor(weights)
    if precision == PrecisionMode.INT8_PER_CHANNEL:
        return quantize_int8_per_channel(weights)
    if precision == PrecisionMode.INT4_GROUP:
        return quantize_int4_group(weights, group_size=group_size)
    raise ValueError(f"Unsupported precision mode: {precision}")


def dequantize_tensor(qt: QuantizedTensor) -> np.ndarray:
    """Reconstruct an approximate FP32 array from a QuantizedTensor."""
    if qt.precision == PrecisionMode.FP32:
        return qt.data.astype(np.float32, copy=False)

    if qt.precision == PrecisionMode.FP16:
        return qt.data.astype(np.float32)

    if qt.precision == PrecisionMode.INT8_PER_TENSOR:
        assert qt.scales is not None
        return qt.data.astype(np.float32) * float(qt.scales[0])

    if qt.precision == PrecisionMode.INT8_PER_CHANNEL:
        assert qt.scales is not None
        scale_shape = (qt.shape[0],) + (1,) * (len(qt.shape) - 1)
        return qt.data.astype(np.float32) * qt.scales.reshape(scale_shape)

    if qt.precision == PrecisionMode.INT4_GROUP:
        assert qt.scales is not None
        unpacked = unpack_int4(qt.data, qt.num_elements).astype(np.float32)
        pad_len = (-qt.num_elements) % qt.group_size
        if pad_len:
            unpacked = np.pad(unpacked, (0, pad_len), mode="constant")
        groups = unpacked.reshape(-1, qt.group_size)
        scales = qt.scales.astype(np.float32).reshape(-1, 1)
        reconstructed = (groups * scales).reshape(-1)[: qt.num_elements]
        return reconstructed.reshape(qt.shape)

    raise ValueError(f"Unsupported precision mode: {qt.precision}")


def quantized_linear(
    x: np.ndarray,
    qt_weight: QuantizedTensor,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Execute linear projection `x @ W.T + bias` using a quantized weight matrix."""
    x32 = np.asarray(x, dtype=np.float32)
    if qt_weight.precision == PrecisionMode.FP32:
        out = x32 @ qt_weight.data.T
    elif qt_weight.precision == PrecisionMode.INT8_PER_TENSOR:
        assert qt_weight.scales is not None
        # Keep scale outside GEMM to avoid allocating a full scaled weight copy per batch.
        out = (x32 @ qt_weight.data.astype(np.float32).T) * float(qt_weight.scales[0])
    elif qt_weight.precision == PrecisionMode.INT8_PER_CHANNEL:
        assert qt_weight.scales is not None
        out = (x32 @ qt_weight.data.astype(np.float32).T) * qt_weight.scales.reshape(1, -1)
    else:
        w32 = dequantize_tensor(qt_weight)
        out = x32 @ w32.T

    if bias is not None:
        out = out + bias.astype(np.float32, copy=False)
    return out


def evaluate_quantization(
    originals: list[np.ndarray],
    quantized: list[QuantizedTensor],
) -> QuantizationMetrics:
    """Compute aggregate compression and reconstruction error across weight tensors."""
    if not originals or len(originals) != len(quantized):
        raise ValueError("originals and quantized must be non-empty lists of equal length.")

    precision = quantized[0].precision
    orig_bytes = sum(int(np.asarray(w, dtype=np.float32).nbytes) for w in originals)
    quant_bytes = sum(qt.nbytes for qt in quantized)

    orig_flat = np.concatenate([np.asarray(w, dtype=np.float32).reshape(-1) for w in originals])
    recon_flat = np.concatenate([dequantize_tensor(qt).reshape(-1) for qt in quantized])

    diff = orig_flat - recon_flat
    rmse = float(np.sqrt(np.mean(diff**2)))
    max_abs_err = float(np.max(np.abs(diff)))

    orig_norm = float(np.linalg.norm(orig_flat))
    recon_norm = float(np.linalg.norm(recon_flat))
    cos_sim = (
        float(np.dot(orig_flat, recon_flat) / (orig_norm * recon_norm))
        if orig_norm > 0.0 and recon_norm > 0.0
        else 1.0
    )

    compression_ratio = (orig_bytes / quant_bytes) if quant_bytes > 0 else 1.0
    reduction_pct = ((orig_bytes - quant_bytes) / orig_bytes * 100.0) if orig_bytes > 0 else 0.0

    return QuantizationMetrics(
        precision=precision,
        original_bytes=orig_bytes,
        quantized_bytes=quant_bytes,
        compression_ratio=round(compression_ratio, 3),
        memory_reduction_pct=round(reduction_pct, 2),
        weight_rmse=round(rmse, 6),
        cosine_similarity=round(cos_sim, 6),
        max_abs_error=round(max_abs_err, 6),
    )
