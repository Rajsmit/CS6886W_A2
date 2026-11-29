"""Inference adapters: packed storage between operations, float32 kernels."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.mobilenetv2 import InvertedResidual, MobileNetV2

from .quantizer import PackedTensor, QuantizationConfig


class PackedLayer(nn.Module):
    """Conv2d or Linear with no retained floating-point weight copy."""

    def __init__(self, layer: nn.Module, config: QuantizationConfig):
        super().__init__()
        if not isinstance(layer, (nn.Conv2d, nn.Linear)):
            raise TypeError("Only Conv2d and Linear weights can be packed.")
        if isinstance(layer, nn.Conv2d) and layer.padding_mode != "zeros":
            raise ValueError("Packed convolutions currently require zero padding.")
        self.weight = PackedTensor(layer.weight.detach(), config.bit_width,
                                   config.symmetric, config.per_channel)
        self.register_buffer("bias", layer.bias.detach().clone() if layer.bias is not None else None)
        self.is_conv = isinstance(layer, nn.Conv2d)
        if isinstance(layer, nn.Conv2d):
            self.stride, self.padding = layer.stride, layer.padding
            self.dilation, self.groups = layer.dilation, layer.groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            raise RuntimeError("Packed layers support inference only; call eval().")
        weight = self.weight.dequantize()
        if self.is_conv:
            return F.conv2d(x, weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return F.linear(x, weight, self.bias)


class PackedMobileNet(nn.Module):
    """Traverse MobileNet-v2 with packed activations, including residual skips."""

    @staticmethod
    def validate_model(model: nn.Module) -> None:
        backbone = getattr(model, "mobilenet", model)
        if not isinstance(backbone, MobileNetV2):
            raise TypeError("Activation compression supports torchvision MobileNetV2 and its CIFAR-10 wrapper.")
        allowed = (MobileNetV2, nn.Sequential, InvertedResidual, nn.Conv2d, nn.Linear,
                   nn.BatchNorm2d, nn.ReLU6, nn.ReLU, nn.Dropout, PackedLayer)
        if any(not isinstance(module, allowed) for module in backbone.modules()):
            raise TypeError("MobileNet contains an unsupported operation.")

    def __init__(self, model: nn.Module, config: QuantizationConfig):
        super().__init__()
        self.backbone = getattr(model, "mobilenet", model)
        self.bits = config.activation_bit_width
        self.symmetric = config.activation_symmetric
        self._activation_rows: dict[str, dict] = {}

    def _pack(self, x: torch.Tensor, name: str) -> PackedTensor:
        packed = PackedTensor(x, self.bits, self.symmetric)
        self._activation_rows[name] = {
            "shape": list(x.shape), "original_bytes": x.numel() * x.element_size(),
            **packed.storage_bytes(),
        }
        return packed

    def _execute(self, module: nn.Module, x: PackedTensor, name: str) -> PackedTensor:
        if isinstance(module, nn.Sequential):
            for key, child in module.named_children():
                x = self._execute(child, x, f"{name}.{key}")
            return x
        if isinstance(module, InvertedResidual):
            result = self._execute(module.conv, x, f"{name}.conv")
            if module.use_res_connect:
                # The skip remains packed while the branch executes.
                result = self._pack(x.dequantize() + result.dequantize(), f"{name}.add")
            return result
        dense = x.dequantize()
        output = module(dense)
        del dense
        return self._pack(output, name)

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            raise RuntimeError("Packed activation execution supports inference only; call eval().")
        self._activation_rows.clear()
        state = self._pack(x, "input")
        state = self._execute(self.backbone.features, state, "features")
        pooled = state.dequantize().mean((2, 3))
        state = self._pack(pooled, "global_average_pool")
        del pooled
        classifier = list(self.backbone.classifier.named_children())
        for name, layer in classifier[:-1]:
            state = self._execute(layer, state, f"classifier.{name}")
        # Keep final logits float32 for argmax/loss; no extra output quantization.
        return self.backbone.classifier[-1](state.dequantize())

    def activation_stats(self) -> dict:
        if not self._activation_rows:
            return {"enabled": True, "measured": False}
        original = sum(row["original_bytes"] for row in self._activation_rows.values())
        packed = sum(row["total_bytes"] for row in self._activation_rows.values())
        return {
            "enabled": True, "measured": True,
            "measurement": "Last forward, summed operation-boundary storage; not a simultaneous peak.",
            "original_boundary_bytes": original,
            "packed_boundary_bytes": packed,
            "activation_compression_ratio": original / packed,
            "largest_packed_boundary_bytes": max(row["total_bytes"] for row in self._activation_rows.values()),
            "metadata_bytes": sum(row["metadata_bytes"] for row in self._activation_rows.values()),
            "boundaries": self._activation_rows.copy(),
        }
