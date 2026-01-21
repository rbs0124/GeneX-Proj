"""
my_models_v2.py
===============
GeneX v2.0 실험용 모델 정의:

1) W+ -> S 변환은 StyleGAN2-ADA Generator 내부 affine(modulation) 출력으로부터 추출한다.
2) 부모 S-space를 coarse/medium/fine로 분리하여 3개의 서브 MLP로 융합한다.

주의:
- S-space의 레이어별 style 차원은 512 고정이 아니며(in_channels), 레이어마다 다르다.
- 본 파일은 1차 목표(추출/정의)를 위한 골격 구현이다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn


class MLPBlock(nn.Module):
    """간단한 MLP 블록."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

        # 초기에는 부모 평균이 유지되도록 마지막 레이어를 0으로 초기화 (안정성)
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        if last.bias is not None:
            nn.init.zeros_(last.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class SplitSpec:
    """
    S-code(flat) 벡터를 coarse/medium/fine로 나누는 규격.

    - indices는 per-layer style 리스트 기준의 레이어 인덱스 범위 (python slice처럼 end exclusive)
    - 실제 split은 per-layer dims를 이용해 flat에서 해당 레이어 구간을 잘라낸다.
    """

    coarse_layers: Tuple[int, int] = (0, 4)   # 0..3
    medium_layers: Tuple[int, int] = (4, 8)  # 4..7
    fine_layers: Tuple[int, int] = (8, 18)   # 8..17 (기본 18개라고 가정하지만 실제는 conv+torgb 포함으로 더 많을 수 있음)


class SplitFusionBlock(nn.Module):
    """
    3-Split Fusion MLP:
    - 입력: father_s_flat, mother_s_flat (각 [B, D])
    - 출력: child_s_flat ([B, D])

    구현 전략:
    - flat을 per-layer dims로 다시 분해하여 특정 레이어 범위를 선택
    - 각 범위에 대해 (father||mother) -> delta를 예측
    - child = parent_avg + delta
    """

    def __init__(
        self,
        s_dims: List[int],
        split: SplitSpec = SplitSpec(),
        hidden_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.s_dims = list(s_dims)
        self.split = split

        self.layer_offsets = self._compute_offsets(self.s_dims)  # [(start,end), ...] for each per-layer
        self.total_dim = sum(self.s_dims)

        # 각 그룹의 flat 차원 계산
        self.coarse_dim = self._range_dim(*split.coarse_layers)
        self.medium_dim = self._range_dim(*split.medium_layers)
        self.fine_dim = self._range_dim(*split.fine_layers)

        # 그룹별 MLP (부모 concat -> delta)
        self.coarse_mlp = MLPBlock(in_dim=self.coarse_dim * 2, out_dim=self.coarse_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.medium_mlp = MLPBlock(in_dim=self.medium_dim * 2, out_dim=self.medium_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.fine_mlp = MLPBlock(in_dim=self.fine_dim * 2, out_dim=self.fine_dim, hidden_dim=hidden_dim, dropout=dropout)

    @staticmethod
    def _compute_offsets(dims: List[int]) -> List[Tuple[int, int]]:
        offsets: List[Tuple[int, int]] = []
        cur = 0
        for d in dims:
            offsets.append((cur, cur + d))
            cur += d
        return offsets

    def _range_dim(self, start_layer: int, end_layer: int) -> int:
        start_layer = max(0, start_layer)
        end_layer = min(len(self.s_dims), end_layer)
        if start_layer >= end_layer:
            return 0
        return sum(self.s_dims[start_layer:end_layer])

    def _slice_flat_by_layers(self, flat: torch.Tensor, start_layer: int, end_layer: int) -> torch.Tensor:
        start_layer = max(0, start_layer)
        end_layer = min(len(self.layer_offsets), end_layer)
        if start_layer >= end_layer:
            return flat[:, :0]
        start = self.layer_offsets[start_layer][0]
        end = self.layer_offsets[end_layer - 1][1]
        return flat[:, start:end]

    def _write_flat_by_layers(self, target: torch.Tensor, segment: torch.Tensor, start_layer: int, end_layer: int) -> torch.Tensor:
        start_layer = max(0, start_layer)
        end_layer = min(len(self.layer_offsets), end_layer)
        if start_layer >= end_layer:
            return target
        start = self.layer_offsets[start_layer][0]
        end = self.layer_offsets[end_layer - 1][1]
        target[:, start:end] = segment
        return target

    def forward(self, father_s_flat: torch.Tensor, mother_s_flat: torch.Tensor) -> torch.Tensor:
        if father_s_flat.shape != mother_s_flat.shape:
            raise ValueError(f"father/mother s_flat shape mismatch: {father_s_flat.shape} vs {mother_s_flat.shape}")
        if father_s_flat.shape[1] != self.total_dim:
            raise ValueError(f"expected s_flat dim={self.total_dim}, got {father_s_flat.shape[1]}")

        parent_avg = 0.5 * (father_s_flat + mother_s_flat)
        child = parent_avg.clone()

        # Coarse
        f_c = self._slice_flat_by_layers(father_s_flat, *self.split.coarse_layers)
        m_c = self._slice_flat_by_layers(mother_s_flat, *self.split.coarse_layers)
        avg_c = 0.5 * (f_c + m_c)
        delta_c = self.coarse_mlp(torch.cat([f_c, m_c], dim=1))
        out_c = avg_c + delta_c
        child = self._write_flat_by_layers(child, out_c, *self.split.coarse_layers)

        # Medium
        f_m = self._slice_flat_by_layers(father_s_flat, *self.split.medium_layers)
        m_m = self._slice_flat_by_layers(mother_s_flat, *self.split.medium_layers)
        avg_m = 0.5 * (f_m + m_m)
        delta_m = self.medium_mlp(torch.cat([f_m, m_m], dim=1))
        out_m = avg_m + delta_m
        child = self._write_flat_by_layers(child, out_m, *self.split.medium_layers)

        # Fine
        f_f = self._slice_flat_by_layers(father_s_flat, *self.split.fine_layers)
        m_f = self._slice_flat_by_layers(mother_s_flat, *self.split.fine_layers)
        avg_f = 0.5 * (f_f + m_f)
        delta_f = self.fine_mlp(torch.cat([f_f, m_f], dim=1))
        out_f = avg_f + delta_f
        child = self._write_flat_by_layers(child, out_f, *self.split.fine_layers)

        return child


