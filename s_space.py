"""
s_space.py
==========
GeneX v2.0 실험을 위한 S-space 유틸리티.

본 프로젝트가 사용하는 StyleGAN2-ADA(`stylegan2/training/networks.py`)에서
각 SynthesisLayer/ToRGBLayer는 `affine(w)`를 통해 modulation styles를 계산합니다.
이를 통상 S-space(레이어별 style 코드)로 간주하고, W+(ws) -> S를 추출합니다.

주의:
- StyleGAN2-ADA의 styles 차원은 레이어마다 `in_channels`로 서로 다릅니다 (512 고정 아님).
- 여기서는 (1) 레이어별 styles 리스트, (2) flatten된 벡터를 제공하여 학습에 사용합니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import torch


@dataclass
class SCode:
    """S-space 코드 컨테이너."""
    # conv/torgb 순서대로 styles 텐서 리스트 (각 텐서 shape: [B, C_i])
    per_layer: List[torch.Tensor]
    # per_layer를 concat하여 만든 flatten 형태 (shape: [B, sum(C_i)])
    flat: torch.Tensor
    # per_layer별 채널 수
    dims: List[int]
    # 각 per_layer가 어떤 모듈에서 왔는지 식별 (ex: "b4.conv1", "b8.torgb")
    names: List[str]


def _iter_synthesis_blocks(G) -> List[Tuple[str, torch.nn.Module]]:
    """StyleGAN2-ADA SynthesisNetwork의 b4, b8, ... 블록을 해상도 순서로 반환."""
    synth = G.synthesis
    # 일반적으로 b4, b8, b16, ... 속성으로 존재
    blocks: List[Tuple[int, str, torch.nn.Module]] = []
    for attr in dir(synth):
        if not attr.startswith("b"):
            continue
        res_str = attr[1:]
        if not res_str.isdigit():
            continue
        res = int(res_str)
        blocks.append((res, attr, getattr(synth, attr)))
    blocks.sort(key=lambda x: x[0])
    return [(name, block) for _, name, block in blocks]


@torch.no_grad()
def extract_s_code_from_ws(G, ws: torch.Tensor) -> SCode:
    """
    StyleGAN2-ADA Generator(G_ema)에 대해, W+(ws)로부터 S-space styles를 추출.

    Args:
        G: stylegan2-ada Generator (legacy.load_network_pkl(... )['G_ema'])
        ws: W+ latent codes, shape [B, num_ws, w_dim]

    Returns:
        SCode(per_layer, flat, dims, names)
    """
    if ws.dim() != 3:
        raise ValueError(f"ws must be [B, num_ws, w_dim], got shape={tuple(ws.shape)}")

    B, num_ws, w_dim = ws.shape
    # SynthesisNetwork.forward에서 ws를 block 단위로 소비하는 것과 동일한 순서로 affine만 호출한다.
    w_iter = iter(ws.unbind(dim=1))

    per_layer: List[torch.Tensor] = []
    dims: List[int] = []
    names: List[str] = []

    for block_name, block in _iter_synthesis_blocks(G):
        # b4는 in_channels==0인 첫 블록인 경우가 일반적이며, forward에서는 conv1만 사용
        if getattr(block, "in_channels", None) == 0:
            # conv1
            w = next(w_iter)
            styles = block.conv1.affine(w)  # [B, in_channels]
            per_layer.append(styles)
            dims.append(styles.shape[1])
            names.append(f"{block_name}.conv1")
        else:
            # conv0, conv1
            w0 = next(w_iter)
            s0 = block.conv0.affine(w0)
            per_layer.append(s0)
            dims.append(s0.shape[1])
            names.append(f"{block_name}.conv0")

            w1 = next(w_iter)
            s1 = block.conv1.affine(w1)
            per_layer.append(s1)
            dims.append(s1.shape[1])
            names.append(f"{block_name}.conv1")

        # ToRGB는 is_last 또는 architecture=='skip'일 때 존재하며 forward에서 항상 소비
        if getattr(block, "is_last", False) or getattr(block, "architecture", None) == "skip":
            wt = next(w_iter)
            st = block.torgb.affine(wt)  # weight_gain은 ToRGB.forward 내부에서 곱하지만, S-space로는 affine 출력 자체를 사용
            per_layer.append(st)
            dims.append(st.shape[1])
            names.append(f"{block_name}.torgb")

    # ws 소비가 정확해야 한다 (일부 config에서 다를 수 있으므로 남은 ws가 있으면 경고)
    # python iterator는 남은 개수를 쉽게 알 수 없으므로, 전체 소비량을 계산해서 맞는지 확인
    consumed = len(names)
    if consumed != num_ws:
        # 일부 구성에서는 num_ws가 더 많을 수 있음 (예: additional inputs)
        # 여기서는 학습/추론 전에 문제를 빨리 드러내기 위해 예외를 발생시킨다.
        raise RuntimeError(
            f"S-code extraction consumed {consumed} ws entries, but ws has num_ws={num_ws}. "
            f"StyleGAN config mismatch. names(last)={names[-3:] if names else names}"
        )

    flat = torch.cat(per_layer, dim=1) if len(per_layer) > 0 else torch.empty((B, 0), device=ws.device)
    return SCode(per_layer=per_layer, flat=flat, dims=dims, names=names)


def unflatten_s_code(s_flat: torch.Tensor, s_dims: List[int]) -> List[torch.Tensor]:
    """
    flat 형태의 S-code를 per-layer list로 되돌립니다.

    Args:
        s_flat: [B, sum(s_dims)]
        s_dims: per-layer 채널 수 리스트

    Returns:
        List[Tensor]: 각 원소 shape [B, dim_i]
    """
    if s_flat.dim() != 2:
        raise ValueError(f"s_flat must be [B, D], got shape={tuple(s_flat.shape)}")
    if s_flat.shape[1] != sum(s_dims):
        raise ValueError(f"s_flat dim mismatch: expected {sum(s_dims)}, got {s_flat.shape[1]}")
    out: List[torch.Tensor] = []
    cur = 0
    for d in s_dims:
        out.append(s_flat[:, cur : cur + d])
        cur += d
    return out


