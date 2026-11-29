"""Custom post-training quantization with real packed tensor storage."""

import math
from typing import Optional, Tuple

import torch
from torch import nn


class QuantizationConfig:
    """Independent weight/activation precision; supported widths are 2 to 8 bits."""

    def __init__(
        self,
        bit_width: int = 8,
        symmetric: bool = True,
        per_channel: bool = False,
        quantize_weights: bool = True,
        quantize_activations: bool = False,
        activation_bit_width: int = 8,
        activation_symmetric: bool = False,
    ):
        for name, value in (("bit_width", bit_width), ("activation_bit_width", activation_bit_width)):
            if isinstance(value, bool) or not isinstance(value, int) or not 2 <= value <= 8:
                raise ValueError(f"{name} must be an integer from 2 to 8.")
        self.bit_width = bit_width
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.quantize_weights = quantize_weights
        self.quantize_activations = quantize_activations
        self.activation_bit_width = activation_bit_width
        self.activation_symmetric = activation_symmetric
        self.qmin = -(2 ** (bit_width - 1))
        self.qmax = 2 ** (bit_width - 1) - 1

    def __repr__(self) -> str:
        return f"QuantizationConfig({vars(self)})"


class Quantizer:
    """Float32 scaling and rounding, without PyTorch quantization APIs."""

    @staticmethod
    def _validate(tensor: torch.Tensor, qmin: int, qmax: int) -> None:
        if tensor.dtype != torch.float32 or tensor.numel() == 0:
            raise ValueError("Quantization requires a nonempty float32 tensor.")
        if not torch.isfinite(tensor).all().item():
            raise ValueError("Cannot quantize NaN or infinite values.")
        if qmin >= qmax:
            raise ValueError("Quantization range must be increasing.")

    @staticmethod
    def _extrema(tensor: torch.Tensor, per_channel: bool, dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if per_channel:
            if not 0 <= dim < tensor.ndim:
                raise ValueError("Channel dimension is outside the tensor rank.")
            dims = tuple(i for i in range(tensor.ndim) if i != dim)
            if dims:
                return tensor.amin(dims, keepdim=True), tensor.amax(dims, keepdim=True)
            return tensor, tensor
        return tensor.amin(), tensor.amax()

    @staticmethod
    def symmetric_quantize(
        tensor: torch.Tensor, qmin: int, qmax: int, per_channel: bool = False, dim: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        Quantizer._validate(tensor, qmin, qmax)
        if qmax <= 0:
            raise ValueError("Symmetric quantization needs a positive maximum code.")
        low, high = Quantizer._extrema(tensor, per_channel, dim)
        maximum = torch.maximum(low.abs(), high.abs())
        scale = (maximum / qmax).clamp_min(torch.finfo(torch.float32).tiny)
        scale = torch.where(maximum == 0, torch.ones_like(scale), scale)
        return (tensor / scale).round().clamp(qmin, qmax), scale

    @staticmethod
    def asymmetric_quantize(
        tensor: torch.Tensor, qmin: int, qmax: int, per_channel: bool = False, dim: int = 0
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        Quantizer._validate(tensor, qmin, qmax)
        low, high = Quantizer._extrema(tensor, per_channel, dim)
        # Include zero so constant positive/negative tensors do not collapse.
        low = torch.minimum(low, torch.zeros_like(low))
        high = torch.maximum(high, torch.zeros_like(high))
        scale = ((high - low) / (qmax - qmin)).clamp_min(torch.finfo(torch.float32).tiny)
        scale = torch.where(high == low, torch.ones_like(scale), scale)
        zero_point = (qmin - (low / scale).round()).clamp(qmin, qmax).to(torch.int32)
        codes = (tensor / scale + zero_point).round().clamp(qmin, qmax)
        return codes, (scale, zero_point)

    @staticmethod
    def dequantize(
        quantized_tensor: torch.Tensor, scale: torch.Tensor,
        zero_point: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        codes = quantized_tensor.to(torch.float32)
        return (codes if zero_point is None else codes - zero_point) * scale


class PackedTensor(nn.Module):
    """Byte-packed codes plus registered decoding metadata, on CPU or CUDA."""

    def __init__(self, tensor: torch.Tensor, bits: int, symmetric: bool, per_channel: bool = False):
        super().__init__()
        QuantizationConfig(bit_width=bits)
        self.shape = tuple(tensor.shape)
        self.bits = bits
        self.qmin = -(2 ** (bits - 1))
        qmax = 2 ** (bits - 1) - 1
        with torch.no_grad():
            if symmetric:
                codes, scale = Quantizer.symmetric_quantize(tensor, self.qmin, qmax, per_channel)
                zero_point = torch.empty(0, dtype=torch.int32, device=tensor.device)
            else:
                codes, (scale, zero_point) = Quantizer.asymmetric_quantize(
                    tensor, self.qmin, qmax, per_channel
                )
            self.register_buffer("payload", self._pack((codes - self.qmin).to(torch.int32), bits))
            self.register_buffer("scale", scale.clone())
            self.register_buffer("zero_point", zero_point.clone())
            self.register_buffer("descriptor", torch.tensor(
                [bits, self.qmin, 0 if per_channel else -1, tensor.ndim, *self.shape],
                dtype=torch.int64, device=tensor.device,
            ))

    @staticmethod
    def _pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
        flat = codes.flatten()
        count = flat.numel()
        groups = (count + 7) // 8
        padded = torch.zeros(groups * 8, dtype=torch.int32, device=codes.device)
        padded[:count] = flat
        padded = padded.view(groups, 8)
        packed = torch.zeros((groups, bits), dtype=torch.uint8, device=codes.device)
        # Eight values occupy exactly `bits` bytes; handle cross-byte codes.
        for i in range(8):
            byte, shift = divmod(i * bits, 8)
            value = padded[:, i] << shift
            packed[:, byte] |= (value & 255).to(torch.uint8)
            if shift + bits > 8:
                packed[:, byte + 1] |= (value >> 8).to(torch.uint8)
        return packed.flatten()[:(count * bits + 7) // 8].clone()

    def dequantize(self) -> torch.Tensor:
        count = 1
        for dimension in self.shape:
            count *= dimension
        groups = (count + 7) // 8
        padded = torch.zeros(groups * self.bits, dtype=torch.int32, device=self.payload.device)
        padded[:self.payload.numel()] = self.payload
        padded = padded.view(groups, self.bits)
        codes = torch.empty((groups, 8), dtype=torch.int32, device=self.payload.device)
        for i in range(8):
            byte, shift = divmod(i * self.bits, 8)
            value = padded[:, byte] >> shift
            if shift + self.bits > 8:
                value |= padded[:, byte + 1] << (8 - shift)
            codes[:, i] = value & ((1 << self.bits) - 1)
        signed = codes.flatten()[:count].reshape(self.shape) + self.qmin
        return Quantizer.dequantize(
            signed, self.scale, self.zero_point if self.zero_point.numel() else None
        )

    def storage_bytes(self) -> dict:
        payload = self.payload.numel() * self.payload.element_size()
        scales = self.scale.numel() * self.scale.element_size()
        zeros = self.zero_point.numel() * self.zero_point.element_size()
        descriptor = self.descriptor.numel() * self.descriptor.element_size()
        return {"payload_bytes": payload, "scale_bytes": scales, "zero_point_bytes": zeros,
                "descriptor_bytes": descriptor, "metadata_bytes": scales + zeros + descriptor,
                "total_bytes": payload + scales + zeros + descriptor}


class ModelCompressor:
    """Replace dense Conv2d/Linear weights; optionally use packed MobileNet execution."""

    def __init__(self, model: nn.Module, config: QuantizationConfig):
        self.model = model
        self.config = config
        self.original_size_bytes = sum(
            t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers())
        )
        self.quantization_params = {}
        self.compressed_model = None

    def compress_weights(self) -> nn.Module:
        """Compress in place once; use the returned model for activation inference."""
        from .packed_model import PackedLayer, PackedMobileNet

        if self.compressed_model is not None:
            raise RuntimeError("This model has already been compressed.")
        if any(isinstance(module, PackedLayer) for module in self.model.modules()):
            raise ValueError("Input model already contains packed layers.")
        if self.config.quantize_activations:
            PackedMobileNet.validate_model(self.model)
        if self.config.quantize_weights:
            def replace(parent: nn.Module, prefix: str = "") -> None:
                for name, child in list(parent.named_children()):
                    path = f"{prefix}.{name}" if prefix else name
                    if isinstance(child, (nn.Conv2d, nn.Linear)):
                        packed = PackedLayer(child, self.config)
                        setattr(parent, name, packed)
                        self.quantization_params[path] = {"symmetric": self.config.symmetric}
                    else:
                        replace(child, path)
            if isinstance(self.model, (nn.Conv2d, nn.Linear)):
                self.model = PackedLayer(self.model, self.config)
                self.quantization_params["root"] = {"symmetric": self.config.symmetric}
            else:
                replace(self.model)
        self.model.eval()
        self.compressed_model = (
            PackedMobileNet(self.model, self.config) if self.config.quantize_activations else self.model
        )
        self.compressed_model.eval()
        return self.compressed_model

    def estimate_compressed_size(self) -> dict:
        """Actual persistent tensor storage, including all unchanged buffers."""
        from .packed_model import PackedLayer, PackedMobileNet

        if self.compressed_model is None:
            raise RuntimeError("Compress the model before requesting size statistics.")
        layers = {name: module.weight.storage_bytes()
                  for name, module in self.compressed_model.named_modules()
                  if isinstance(module, PackedLayer)}
        tensors = (*self.compressed_model.parameters(), *self.compressed_model.buffers())
        total = sum(t.numel() * t.element_size() for t in tensors)
        payload = sum(row["payload_bytes"] for row in layers.values())
        overhead = sum(row["metadata_bytes"] for row in layers.values())
        original_weights = sum(
            4 * math.prod(module.weight.shape)
            for module in self.compressed_model.modules() if isinstance(module, PackedLayer)
        )
        return {
            "original_size_bytes": self.original_size_bytes,
            "packed_weight_bytes": payload,
            "overhead_bytes": overhead,
            "unchanged_bytes": total - payload - overhead,
            "total_compressed_bytes": total,
            "original_size_mb": self.original_size_bytes / 1024 ** 2,
            "compressed_weight_size_mb": payload / 1024 ** 2,
            "overhead_mb": overhead / 1024 ** 2,
            "total_compressed_size_mb": total / 1024 ** 2,
            "compression_ratio": self.original_size_bytes / total,
            "weight_compression_ratio": original_weights / (payload + overhead) if layers else None,
            "layers": layers,
            "activations": (
                self.compressed_model.activation_stats()
                if isinstance(self.compressed_model, PackedMobileNet) else {"enabled": False}
            ),
        }

    def get_compression_stats(self) -> dict:
        return {"config": vars(self.config).copy(),
                "size_stats": self.estimate_compressed_size(),
                "num_quantized_layers": len(self.quantization_params)}
