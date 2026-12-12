"""Quantized multi-layer neural network runtime and Ollama local benchmark adapter."""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx
import numpy as np
from pydantic import BaseModel

from src.quantization import (
    QuantizedTensor,
    evaluate_quantization,
    quantize_tensor,
    quantized_linear,
)
from src.schemas import ModelInfoResponse, PrecisionMode, QuantizationMetrics


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


@dataclass
class LinearLayer:
    """Single linear layer storing quantized weights and FP32 bias."""

    weight: QuantizedTensor
    bias: np.ndarray

    def forward(self, x: np.ndarray) -> np.ndarray:
        return quantized_linear(x, self.weight, self.bias)


def generate_synthetic_dataset(
    num_samples: int = 1200,
    input_dim: int = 128,
    num_classes: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a reproducible multi-class telemetry dataset with realistic feature clusters."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 1.4, size=(num_classes, input_dim)).astype(np.float32)
    # Introduce heterogeneous channel scales (common in real sensor/embedding workloads).
    channel_scales = np.exp(rng.uniform(-0.8, 0.8, size=(1, input_dim))).astype(np.float32)

    labels = rng.integers(0, num_classes, size=num_samples, dtype=np.int64)
    noise = rng.normal(0.0, 1.35, size=(num_samples, input_dim)).astype(np.float32)
    features = (centers[labels] + noise) * channel_scales
    return np.ascontiguousarray(features, dtype=np.float32), labels


class QuantizedMLPClassifier:
    """Multi-layer neural classifier supporting seamless post-training quantization."""

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dims: list[int] | None = None,
        num_classes: int = 8,
        seed: int = 42,
        model_name: str = "telemetry-mlp-classifier",
    ) -> None:
        self.model_name = model_name
        self.input_dim = input_dim
        self.hidden_dims = list(hidden_dims) if hidden_dims is not None else [512, 512, 256]
        self.num_classes = num_classes
        self.precision = PrecisionMode.FP32
        self.group_size = 32

        rng = np.random.default_rng(seed)
        dims = [input_dim, *self.hidden_dims, num_classes]
        self._fp32_weights: list[np.ndarray] = []
        self._biases: list[np.ndarray] = []

        for in_d, out_d in zip(dims[:-1], dims[1:], strict=True):
            # He initialization for ReLU layers + mild output-channel scale variation.
            std = float(np.sqrt(2.0 / in_d))
            w = rng.normal(0.0, std, size=(out_d, in_d)).astype(np.float32)
            b = np.zeros(out_d, dtype=np.float32)
            self._fp32_weights.append(w)
            self._biases.append(b)

        self.layers: list[LinearLayer] = [
            LinearLayer(weight=quantize_tensor(w, PrecisionMode.FP32), bias=b)
            for w, b in zip(self._fp32_weights, self._biases, strict=True)
        ]

    @property
    def num_parameters(self) -> int:
        return sum(
            int(w.size + b.size)
            for w, b in zip(self._fp32_weights, self._biases, strict=True)
        )

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 18,
        batch_size: int = 64,
        lr: float = 0.04,
        seed: int = 42,
    ) -> None:
        """Train FP32 weights via mini-batch SGD with ReLU activations and cross-entropy loss."""
        rng = np.random.default_rng(seed)
        n = x_train.shape[0]
        num_layers = len(self._fp32_weights)

        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = x_train[idx]
                yb = y_train[idx]
                bsz = xb.shape[0]

                # Forward pass caching activations
                activations: list[np.ndarray] = [xb]
                pre_acts: list[np.ndarray] = []
                h = xb
                for layer_i in range(num_layers):
                    z = h @ self._fp32_weights[layer_i].T + self._biases[layer_i]
                    pre_acts.append(z)
                    h = _relu(z) if layer_i < num_layers - 1 else z
                    activations.append(h)

                probs = _softmax(activations[-1])
                grad = probs
                grad[np.arange(bsz), yb] -= 1.0
                grad /= float(bsz)

                # Backpropagation
                for layer_i in range(num_layers - 1, -1, -1):
                    a_prev = activations[layer_i]
                    dw = grad.T @ a_prev
                    db = np.sum(grad, axis=0)
                    if layer_i > 0:
                        grad = (grad @ self._fp32_weights[layer_i]) * (pre_acts[layer_i - 1] > 0.0)
                    self._fp32_weights[layer_i] -= lr * dw
                    self._biases[layer_i] -= lr * db

        # Refresh active quantized layers in FP32
        self.apply_quantization(self.precision, group_size=self.group_size)

    def apply_quantization(
        self,
        precision: PrecisionMode,
        group_size: int = 32,
    ) -> QuantizationMetrics:
        """Quantize all linear layer weights in-place to the requested precision."""
        self.precision = precision
        self.group_size = group_size
        quantized_weights = [
            quantize_tensor(w, precision=precision, group_size=group_size)
            for w in self._fp32_weights
        ]
        self.layers = [
            LinearLayer(weight=qt, bias=b)
            for qt, b in zip(quantized_weights, self._biases, strict=True)
        ]
        return evaluate_quantization(self._fp32_weights, quantized_weights)

    def clone_quantized(
        self,
        precision: PrecisionMode,
        group_size: int = 32,
    ) -> tuple[QuantizedMLPClassifier, QuantizationMetrics]:
        """Return a shallow-weight copy quantized to the requested precision."""
        clone = QuantizedMLPClassifier(
            input_dim=self.input_dim,
            hidden_dims=self.hidden_dims,
            num_classes=self.num_classes,
            model_name=self.model_name,
        )
        clone._fp32_weights = [w.copy() for w in self._fp32_weights]
        clone._biases = [b.copy() for b in self._biases]
        metrics = clone.apply_quantization(precision=precision, group_size=group_size)
        return clone, metrics

    def predict_batch(self, x: np.ndarray) -> np.ndarray:
        """Run batched forward pass and return class probabilities of shape (B, num_classes)."""
        h = np.asarray(x, dtype=np.float32)
        if h.ndim == 1:
            h = h.reshape(1, -1)
        if h.shape[1] != self.input_dim:
            raise ValueError(f"Expected feature dim {self.input_dim}, got {h.shape[1]}.")

        for idx, layer in enumerate(self.layers):
            h = layer.forward(h)
            if idx < len(self.layers) - 1:
                h = _relu(h)
        return _softmax(h)

    def evaluate_accuracy(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute top-1 classification accuracy on (x, y)."""
        probs = self.predict_batch(x)
        preds = np.argmax(probs, axis=1)
        return float(np.mean(preds == y))

    def quantization_metrics(self) -> QuantizationMetrics:
        """Compute current quantization compression & fidelity metrics against FP32 weights."""
        return evaluate_quantization(self._fp32_weights, [layer.weight for layer in self.layers])

    def model_info(self) -> ModelInfoResponse:
        """Return structured model metadata and compression telemetry."""
        q_metrics = self.quantization_metrics()
        return ModelInfoResponse(
            model_name=self.model_name,
            input_dim=self.input_dim,
            hidden_dims=list(self.hidden_dims),
            num_classes=self.num_classes,
            num_parameters=self.num_parameters,
            precision=self.precision,
            weight_kb=round(q_metrics.quantized_bytes / 1024.0, 2),
            compression_ratio=q_metrics.compression_ratio,
            memory_reduction_pct=q_metrics.memory_reduction_pct,
        )


class OllamaBenchResult(BaseModel):
    """Throughput and latency measurements from a local Ollama GGUF model."""

    model: str
    prompt_tokens: int
    generated_tokens: int
    tokens_per_sec: float
    wall_ms: float


class OllamaBenchmarkAdapter:
    """Optional live profiler for local quantized GGUF models served by Ollama."""

    def __init__(self, base_url: str = "http://localhost:11434", timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def benchmark_prompt(
        self,
        model: str,
        prompt: str = "Explain INT8 quantization in two concise sentences.",
        num_predict: int = 64,
    ) -> OllamaBenchResult:
        """Run one non-streaming generation and extract Ollama's native token throughput."""
        t0 = time.perf_counter()
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": num_predict},
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()

        wall_ms = (time.perf_counter() - t0) * 1000.0
        eval_count = int(data.get("eval_count", 0))
        eval_duration_ns = int(data.get("eval_duration", 0))
        prompt_count = int(data.get("prompt_eval_count", 0))
        tok_per_sec = (
            eval_count / (eval_duration_ns / 1e9)
            if eval_duration_ns > 0
            else (eval_count / max(wall_ms / 1000.0, 1e-6))
        )
        return OllamaBenchResult(
            model=model,
            prompt_tokens=prompt_count,
            generated_tokens=eval_count,
            tokens_per_sec=round(tok_per_sec, 2),
            wall_ms=round(wall_ms, 2),
        )
