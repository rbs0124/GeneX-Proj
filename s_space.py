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


@torch.no_grad()
def extract_s_code_from_ws(G, ws: torch.Tensor) -> SCode:
    """
    StyleGAN2-ADA Generator(G_ema)에 대해, W+(ws)로부터 S-space styles를 추출.
    
    SynthesisNetwork.forward의 ws 소비 로직을 정확히 따라갑니다:
    - 각 블록은 block.num_conv + block.num_torgb 만큼 ws를 소비
    - w_idx는 block.num_conv만 증가 (num_torgb는 다음 블록 계산에 포함되지 않음)

    Args:
        G: stylegan2-ada Generator (legacy.load_network_pkl(... )['G_ema'])
        ws: W+ latent codes, shape [B, num_ws, w_dim]

    Returns:
        SCode(per_layer, flat, dims, names)
    """
    if ws.dim() != 3:
        raise ValueError(f"ws must be [B, num_ws, w_dim], got shape={tuple(ws.shape)}")

    B, num_ws, w_dim = ws.shape
    synth = G.synthesis
    
    # SynthesisNetwork.forward와 동일한 방식으로 ws를 블록별로 분할
    block_resolutions = synth.block_resolutions
    w_idx = 0
    block_ws_list = []
    
    for res in block_resolutions:
        block = getattr(synth, f'b{res}')
        # 각 블록은 num_conv + num_torgb 만큼 ws를 가져옴
        block_ws = ws.narrow(1, w_idx, block.num_conv + block.num_torgb)
        block_ws_list.append((res, block, block_ws))
        # w_idx는 num_conv만 증가 (SynthesisNetwork.forward와 동일)
        w_idx += block.num_conv

    per_layer: List[torch.Tensor] = []
    dims: List[int] = []
    names: List[str] = []

    # 각 블록의 ws를 순회하며 S-code 추출
    for res, block, block_ws in block_ws_list:
        # block_ws는 [B, num_conv + num_torgb, w_dim] 형태
        block_w_iter = iter(block_ws.unbind(dim=1))
        
        # 첫 번째 블록 (in_channels == 0): conv1만
        if block.in_channels == 0:
            # conv1
            w = next(block_w_iter)
            styles = block.conv1.affine(w)
            per_layer.append(styles)
            dims.append(styles.shape[1])
            names.append(f"b{res}.conv1")
        else:
            # conv0, conv1
            w0 = next(block_w_iter)
            s0 = block.conv0.affine(w0)
            per_layer.append(s0)
            dims.append(s0.shape[1])
            names.append(f"b{res}.conv0")

            w1 = next(block_w_iter)
            s1 = block.conv1.affine(w1)
            per_layer.append(s1)
            dims.append(s1.shape[1])
            names.append(f"b{res}.conv1")

        # ToRGB: is_last 또는 architecture=='skip'일 때 존재
        if block.is_last or block.architecture == 'skip':
            wt = next(block_w_iter)
            st = block.torgb.affine(wt)
            per_layer.append(st)
            dims.append(st.shape[1])
            names.append(f"b{res}.torgb")

    # ws 소비 확인
    consumed = len(names)
    if consumed != num_ws:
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


