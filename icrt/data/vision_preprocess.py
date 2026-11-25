"""GPU image preprocessing for ICRT: uint8 frames to normalized CrossMAE input (added for OPTIC).

Deterministic inference-style preprocessing resolved from timm: resize by crop_pct, center crop, normalize.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

_SUPPORTED_INTERPOLATIONS = {"bilinear", "bicubic"}


@dataclasses.dataclass(frozen=True)
class VisionPreprocessConfig:
    """Deterministic inference-style preprocessing resolved from timm."""

    input_size: tuple[int, int]
    crop_pct: float
    interpolation: str
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    antialias: bool = True

    def __post_init__(self) -> None:
        height, width = self.input_size
        if height <= 0 or width <= 0:
            raise ValueError(f"input_size must be positive, got {self.input_size}.")
        if not 0.0 < self.crop_pct <= 1.0:
            raise ValueError(f"crop_pct must be in (0,1], got {self.crop_pct}.")
        if self.interpolation not in _SUPPORTED_INTERPOLATIONS:
            raise ValueError(
                f"Only {_SUPPORTED_INTERPOLATIONS} interpolation is supported, got {self.interpolation!r}."
            )
        if (
            len(self.mean) != 3
            or len(self.std) != 3
            or any(value <= 0 for value in self.std)
        ):
            raise ValueError(
                "mean/std must be three-channel values and std must be positive."
            )

    @classmethod
    def from_timm_data_config(
        cls, config: Mapping[str, Any]
    ) -> "VisionPreprocessConfig":
        """Create the GPU contract from ``timm.data.resolve_data_config`` output."""

        raw_size = config.get("input_size")
        if (
            not isinstance(raw_size, (tuple, list))
            or len(raw_size) != 3
            or int(raw_size[0]) != 3
        ):
            raise ValueError(f"timm input_size must be [3,H,W], got {raw_size!r}.")
        mean = config.get("mean")
        std = config.get("std")
        if not isinstance(mean, (tuple, list)) or not isinstance(std, (tuple, list)):
            raise ValueError("timm data config must contain mean and std sequences.")
        return cls(
            input_size=(int(raw_size[1]), int(raw_size[2])),
            crop_pct=float(config.get("crop_pct", 1.0)),
            interpolation=str(config.get("interpolation", "bicubic")),
            mean=tuple(float(value) for value in mean),
            std=tuple(float(value) for value in std),
        )


class VisionPreprocessor(torch.nn.Module):
    """Convert a pinned uint8 NHWC batch into normalized contiguous NCHW."""

    def __init__(self, config: VisionPreprocessConfig) -> None:
        super().__init__()
        self.config = config
        mean = torch.tensor(config.mean, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(config.std, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer(
            "mean",
            mean,
            persistent=False,
        )
        self.register_buffer(
            "std",
            std,
            persistent=False,
        )
        target_height, target_width = config.input_size
        padding_observation = torch.zeros(
            (1, 3, target_height, target_width), dtype=torch.float32
        )
        padding_observation.sub_(mean).div_(std)
        self.register_buffer(
            "padding_observation",
            padding_observation,
            persistent=False,
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if (
            observation.dtype != torch.uint8
            or observation.ndim != 6
            or observation.shape[-1] != 3
        ):
            raise ValueError(
                "Observation must be uint8 [B,T,N,H,W,3], got "
                f"{observation.dtype} {tuple(observation.shape)}."
            )
        (
            batch_size,
            sequence_length,
            num_cameras,
            source_height,
            source_width,
            _,
        ) = observation.shape
        target_height, target_width = self.config.input_size
        if source_height != source_width or target_height != target_width:
            raise ValueError(
                "Preprocessing requires square source and target images, got "
                f"{source_height}x{source_width} and {target_height}x{target_width}."
            )

        flattened = observation.reshape(-1, source_height, source_width, 3).permute(
            0, 3, 1, 2
        )
        flattened = flattened.to(dtype=torch.float32).mul_(1.0 / 255.0)

        resize_height = int(math.floor(target_height / self.config.crop_pct))
        resize_width = int(math.floor(target_width / self.config.crop_pct))
        if (source_height, source_width) != (resize_height, resize_width):
            flattened = F.interpolate(
                flattened,
                size=(resize_height, resize_width),
                mode=self.config.interpolation,
                align_corners=False,
                antialias=self.config.antialias,
            )

        top = (resize_height - target_height) // 2
        left = (resize_width - target_width) // 2
        if top < 0 or left < 0:
            raise ValueError(
                f"Resolved resize {resize_height}x{resize_width} is smaller than crop {target_height}x{target_width}."
            )
        flattened = flattened[
            :, :, top : top + target_height, left : left + target_width
        ]
        flattened = flattened.sub(self.mean).div(self.std).contiguous()
        return flattened.view(
            batch_size, sequence_length, num_cameras, 3, target_height, target_width
        )
