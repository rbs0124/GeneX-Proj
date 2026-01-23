"""
s_space.py
==========
GeneX v2.0 실험을 위한 S-space 유틸리티.
(버그 수정: W+ 인덱스 공유 로직 적용)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List
import torch

@dataclass
class SCode:
    """S-space 코드 컨테이너."""
    per_layer: List[torch.Tensor]
    flat: torch.Tensor
    dims: List[int]
    names: List[str]

@torch.no_grad()
def extract_s_code_from_ws(G, ws: torch.Tensor) -> SCode:
    """
    StyleGAN2 Generator와 W+ 코드를 받아 S-code를 추출합니다.
    *수정됨: StyleGAN2의 Skip 구조에 따른 W 인덱스 공유(Overlap) 처리
    
    Args:
        G: stylegan2-ada Generator (legacy.load_network_pkl(... )['G_ema'])
        ws: W+ latent codes, shape [B, num_ws, w_dim]

    Returns:
        SCode(per_layer, flat, dims, names)
    """
    if ws.dim() != 3:
        raise ValueError(f"ws must be [B, num_ws, w_dim], got shape={tuple(ws.shape)}")
    
    # ws: [B, 18, 512]
    per_layer = []
    dims = []
    names = []
    
    # W+ 벡터에서 현재 사용할 인덱스
    w_idx = 0
    
    # 해상도별 블록 순회 (4, 8, ... 1024)
    for res in G.synthesis.block_resolutions:
        block = getattr(G.synthesis, f'b{res}')
        
        # --- 4x4 해상도 (첫 블록) ---
        if res == 4:
            # Conv1 (ws[0])
            w_conv1 = ws[:, w_idx]
            s_conv1 = block.conv1.affine(w_conv1)
            _add_layer(per_layer, dims, names, s_conv1, f"b{res}.conv1")
            
            # ToRGB (ws[1]) - 보통 존재함
            if hasattr(block, 'torgb'):
                w_torgb = ws[:, w_idx + 1]
                s_torgb = block.torgb.affine(w_torgb)
                _add_layer(per_layer, dims, names, s_torgb, f"b{res}.torgb")
            
            # 4x4 블록은 W를 1개만큼 진행시킴 (다음 블록은 ws[1]부터 시작)
            w_idx += 1
            
        # --- 8x8 이상 해상도 ---
        else:
            # Conv0 (ws[w_idx]) - 이전 블록의 ToRGB와 W 공유
            w_conv0 = ws[:, w_idx]
            s_conv0 = block.conv0.affine(w_conv0)
            _add_layer(per_layer, dims, names, s_conv0, f"b{res}.conv0")
            
            # Conv1 (ws[w_idx+1])
            w_conv1 = ws[:, w_idx + 1]
            s_conv1 = block.conv1.affine(w_conv1)
            _add_layer(per_layer, dims, names, s_conv1, f"b{res}.conv1")
            
            # ToRGB (ws[w_idx+2])
            if hasattr(block, 'torgb'):
                w_torgb = ws[:, w_idx + 2]
                s_torgb = block.torgb.affine(w_torgb)
                _add_layer(per_layer, dims, names, s_torgb, f"b{res}.torgb")
            
            # 일반 블록은 W를 2개만큼 진행시킴
            w_idx += 2

    # Flatten
    flat = torch.cat(per_layer, dim=1) if len(per_layer) > 0 else torch.empty((ws.shape[0], 0), device=ws.device)
    
    return SCode(per_layer=per_layer, flat=flat, dims=dims, names=names)


def _add_layer(per_layer, dims, names, tensor, name):
    """Helper to append layer info."""
    per_layer.append(tensor)
    dims.append(tensor.shape[1])
    names.append(name)


def unflatten_s_code(s_flat: torch.Tensor, s_dims: List[int]) -> List[torch.Tensor]:
    """flat 형태의 S-code를 per-layer list로 되돌립니다."""
    if s_flat.dim() != 2:
        raise ValueError(f"s_flat must be [B, D], got shape={tuple(s_flat.shape)}")
    if s_flat.shape[1] != sum(s_dims):
        raise ValueError(f"s_flat dim mismatch: expected {sum(s_dims)}, got {s_flat.shape[1]}")
    return list(torch.split(s_flat, s_dims, dim=1))
