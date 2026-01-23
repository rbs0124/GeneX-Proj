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
    StyleGAN2 Generator와 W+ 코드를 받아 S-code(Style)를 추출합니다.
    버그 수정: W+ 인덱스 밀림 현상 해결 (ToRGB가 w_iter를 소비하도록 변경)
    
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
    block_resolutions = synth.block_resolutions
    
    # ws를 리스트로 변환 (순차 소비를 위해)
    # ws.unbind(dim=1) -> list of [B, 512]
    w_iter = iter(ws.unbind(dim=1))
    
    per_layer: List[torch.Tensor] = []
    dims: List[int] = []
    names: List[str] = []
    
    # Generator의 해상도별 블록 순회 (4, 8, ..., 1024)
    # G.synthesis.block_resolutions는 [4, 8, ... 1024] 순서임이 보장됨
    for res in block_resolutions:
        block = getattr(synth, f'b{res}')
        
        # --- Conv0 (해상도 4x4에는 없음) ---
        if res > 4:
            w = next(w_iter)
            # affine 레이어 통과 (Modulation Weight 추출)
            s = block.conv0.affine(w)
            per_layer.append(s)
            dims.append(s.shape[1])
            names.append(f"b{res}.conv0")
            
        # --- Conv1 (모든 해상도에 있음) ---
        w = next(w_iter)
        s = block.conv1.affine(w)
        per_layer.append(s)
        dims.append(s.shape[1])
        names.append(f"b{res}.conv1")
        
        # --- ToRGB (FFHQ는 'skip' 구조이므로 모든 블록에 존재) ---
        # 기존 코드의 버그: 여기서 next(w_iter)를 안 하고 이상한 값을 썼음
        if getattr(block, 'is_last', False) or getattr(block, 'architecture', None) == 'skip':
            w = next(w_iter)  # <--- [중요] 여기서 w를 소비해야 밀리지 않음!
            s = block.torgb.affine(w)
            
            # 주의: ToRGB는 networks.py에서 weight_gain을 곱하므로, 
            # 여기서는 'raw affine output'만 가져가면 됨.
            per_layer.append(s)
            dims.append(s.shape[1])
            names.append(f"b{res}.torgb")

    # Flatten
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


