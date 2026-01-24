"""
s_space.py
==========
GeneX v2.0 실험을 위한 S-space 유틸리티.
(최종 수정: W+ 인덱스 공유 및 StopIteration 해결 버전)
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

def extract_s_code_from_ws(G, ws):
    """
    StyleGAN2 Generator와 W+ 코드를 받아 S-code를 추출합니다.
    StyleGAN2 구조상 앞 블록의 ToRGB와 뒤 블록의 Conv0가 W 벡터를 공유하므로,
    인덱스(w_idx)를 직접 계산하여 접근합니다.
    """
    # ws: [B, 18, 512]
    per_layer = []
    dims = []
    names = []
    
    # W+ 벡터에서 현재 사용할 글로벌 인덱스
    w_idx = 0
    
    # 해상도별 블록 순회 (4, 8, ... 1024)
    for res in G.synthesis.block_resolutions:
        block = getattr(G.synthesis, f'b{res}')
        
        # --- 4x4 해상도 (첫 블록) ---
        if res == 4:
            # 4x4는 Conv0가 없음
            # Conv1: ws[0]
            w_conv1 = ws[:, w_idx]
            s_conv1 = block.conv1.affine(w_conv1)
            _add_layer(per_layer, dims, names, s_conv1, f"b{res}.conv1")
            
            # ToRGB: ws[1]
            if hasattr(block, 'torgb'):
                w_torgb = ws[:, w_idx + 1]
                s_torgb = block.torgb.affine(w_torgb)
                _add_layer(per_layer, dims, names, s_torgb, f"b{res}.torgb")
            
            # 4x4 블록은 Conv 레이어가 1개이므로 인덱스 1 증가 (다음 블록은 ws[1]부터 시작)
            w_idx += 1
            
        # --- 8x8 이상 해상도 ---
        else:
            # Conv0: ws[w_idx] (이전 블록의 ToRGB와 W 공유)
            w_conv0 = ws[:, w_idx]
            s_conv0 = block.conv0.affine(w_conv0)
            _add_layer(per_layer, dims, names, s_conv0, f"b{res}.conv0")
            
            # Conv1: ws[w_idx+1]
            w_conv1 = ws[:, w_idx + 1]
            s_conv1 = block.conv1.affine(w_conv1)
            _add_layer(per_layer, dims, names, s_conv1, f"b{res}.conv1")
            
            # ToRGB: ws[w_idx+2]
            if hasattr(block, 'torgb'):
                w_torgb = ws[:, w_idx + 2]
                s_torgb = block.torgb.affine(w_torgb)
                _add_layer(per_layer, dims, names, s_torgb, f"b{res}.torgb")
            
            # 8x8 이상은 Conv 레이어가 2개이므로 인덱스 2 증가
            w_idx += 2

    # Flatten (Fusion 모델 입력용)
    if len(per_layer) > 0:
        flat = torch.cat(per_layer, dim=1)
    else:
        flat = torch.empty((ws.shape[0], 0), device=ws.device)
    
    return SCode(per_layer=per_layer, flat=flat, dims=dims, names=names)

def _add_layer(per_layer, dims, names, tensor, name):
    """레이어 정보를 리스트에 추가하는 헬퍼 함수"""
    per_layer.append(tensor)
    dims.append(tensor.shape[1])
    names.append(name)

def unflatten_s_code(s_flat: torch.Tensor, s_dims: List[int]) -> List[torch.Tensor]:
    """flat 형태의 S-code를 per-layer list로 되돌립니다."""
    return list(torch.split(s_flat, s_dims, dim=1))
