"""
age_gender_utils.py
====================
GeneX 추론 후처리(post-hoc) 나이 조정 / 성별 조건화 유틸리티.

배경
----
SplitFusionBlock은 재학습하지 않는다. 대신 이미 검증된 공개 잠재공간 방향벡터
(InterFaceGAN, e4e 공식 배포)를 S-Space로 정확히 옮겨서, 학습된 s_child에
"후처리로" 더하는 방식으로 나이/성별을 조정한다.

왜 W+가 아니라 S-Space에서 더하는가
-----------------------------------
SplitFusionBlock은 W+가 아니라 S-Space(z_f, z_m -> s_child)에서 동작하므로,
"자녀의 W+"라는 것이 애초에 존재하지 않는다. 따라서 방향벡터를 적용하려면
S-Space에서 직접 더해야 한다.

StyleGAN2의 W -> S 변환(affine modulation layer, stylegan2/training/networks.py의
FullyConnectedLayer)은 **선형(affine)** 이다:

    s = (w @ weight.T) * weight_gain + bias * bias_gain

방향벡터(delta_w = w_old - w_young 같은 차이벡터)를 이 식에 넣으면 bias 항은
상쇄되므로:

    delta_s = (delta_w @ weight.T) * weight_gain

이것으로 W+ 공간의 방향벡터를 근사 없이 "정확하게" S-Space 방향벡터로 변환할 수
있다. (별도 회귀나 샘플링이 필요 없는 해석적 변환)

사용하는 사전학습 방향벡터 (다운로드/출처)
------------------------------------------
- 나이(age): e4e 공식 저장소에 포함된 InterFaceGAN 방향벡터
    e4e/editings/interfacegan_directions/age.pt  (이미 리포에 포함되어 있음)
    출처: https://github.com/omertov/encoder4editing
- 나이(age, 대체/검증용): pretrained_models/age.npy (18, 512), W+ per-layer
    InterFaceGAN(Shen et al., CVPR 2020) 계열 공개 boundary를 변환한 파일.
    출처: https://github.com/genforce/interfacegan
- 성별(gender): pretrained_models/gender.npy, stylegan_ffhq_gender_w_boundary.npy
    출처: https://github.com/genforce/interfacegan (stylegan_ffhq 계열 boundary)
    (novel/05_gender_control.md 참고)

이 파일들이 없다면 위 저장소에서 내려받아 pretrained_models/ 아래 배치하면 된다.

나이 스칼라 <-> 실제 나이 차이(년) 캘리브레이션
------------------------------------------------
방향벡터의 스칼라 배수는 그 자체로는 "몇 살 차이"인지 알 수 없다. 이를 위해
calibrate_age_direction.py를 (GPU 환경에서, InsightFace 설치 후) 한 번 실행하면
pretrained_models/age_calibration.json 이 생성되고, AgeCalibration 클래스가
이를 읽어 "나이 차이(년) -> 스칼라" 변환을 제공한다.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import torch


# ==================================================================================
# 1. 방향벡터 로드 (W+ 공간, [18, 512])
# ==================================================================================

def load_w_plus_direction(path: str, device) -> torch.Tensor:
    """
    .pt 또는 .npy 형식의 W(+) 방향벡터를 [18, 512] 형태로 정규화하여 로드한다.

    지원 형식:
    - [512]                -> 모든 레이어에 동일하게 적용 (broadcast)
    - [1, 512]              -> 모든 레이어에 동일하게 적용 (broadcast)
    - [N, 512] (N < 18)     -> 앞 N개 레이어만 적용, 나머지는 0
    - [18, 512]             -> 그대로 사용
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"방향벡터 파일을 찾을 수 없습니다: {path}\n"
            f"  (docstring 상단의 '사용하는 사전학습 방향벡터' 절 참고, 다운로드 필요)"
        )

    if path.endswith(".pt"):
        direction = torch.load(path, map_location="cpu")
        if isinstance(direction, dict):
            # e4e 공식 배포 파일은 종종 {'direction': tensor} 형태로 저장되어 있음
            direction = direction.get("direction", next(iter(direction.values())))
        direction = direction.float()
    else:
        direction = torch.from_numpy(np.load(path)).float()

    direction = direction.squeeze()
    if direction.dim() == 1:
        direction = direction.unsqueeze(0).repeat(18, 1)
    elif direction.dim() == 2 and direction.size(0) == 1:
        direction = direction.repeat(18, 1)
    elif direction.dim() == 2 and direction.size(0) != 18:
        full_direction = torch.zeros(18, direction.size(1))
        full_direction[: direction.size(0), :] = direction
        direction = full_direction

    if direction.shape != (18, 512):
        raise ValueError(f"예상치 못한 방향벡터 형태: {tuple(direction.shape)} (기대: (18, 512))")

    return direction.to(device)


# ==================================================================================
# 2. W+ 방향벡터 -> S-Space 방향벡터 (해석적/정확한 변환)
# ==================================================================================

def compute_s_space_direction(G, w_direction: torch.Tensor) -> List[torch.Tensor]:
    """
    W+ 공간 방향벡터([18, 512])를 StyleGAN2 affine(modulation) 레이어를 통해
    S-Space per-layer 방향벡터 리스트로 정확히 변환한다.

    s_space.py의 extract_s_code_from_ws와 동일한 W+ 인덱스 매핑을 사용한다
    (앞 블록의 ToRGB와 뒤 블록의 Conv0가 W 인덱스를 공유하는 구조 반영).

    affine 레이어(FullyConnectedLayer)는 s = (w @ W^T) * gain + bias 형태의
    선형 변환이므로, 방향벡터(delta_w)를 넣으면 bias 항이 상쇄되어
    delta_s = (delta_w @ W^T) * gain 로 정확히 계산된다 (근사/샘플링 불필요).
    """
    per_layer: List[torch.Tensor] = []
    w_idx = 0

    def _affine_direction(affine_layer, w_dir_vec: torch.Tensor) -> torch.Tensor:
        # w_dir_vec: [512] -> 출력: [1, out_features]
        weight = affine_layer.weight.to(w_dir_vec.dtype)
        gain = affine_layer.weight_gain
        return (w_dir_vec.unsqueeze(0) @ weight.t()) * gain

    for res in G.synthesis.block_resolutions:
        block = getattr(G.synthesis, f"b{res}")

        if res == 4:
            w_conv1 = w_direction[w_idx]
            per_layer.append(_affine_direction(block.conv1.affine, w_conv1))
            if hasattr(block, "torgb"):
                w_torgb = w_direction[w_idx + 1]
                per_layer.append(_affine_direction(block.torgb.affine, w_torgb))
            w_idx += 1
        else:
            w_conv0 = w_direction[w_idx]
            per_layer.append(_affine_direction(block.conv0.affine, w_conv0))
            w_conv1 = w_direction[w_idx + 1]
            per_layer.append(_affine_direction(block.conv1.affine, w_conv1))
            if hasattr(block, "torgb"):
                w_torgb = w_direction[w_idx + 2]
                per_layer.append(_affine_direction(block.torgb.affine, w_torgb))
            w_idx += 2

    return per_layer


_DIRECTION_CACHE = {}


def get_s_space_direction(G, w_direction_path: str, device, cache_path: Optional[str] = None) -> List[torch.Tensor]:
    """
    캐시를 사용해 S-Space 방향벡터를 얻는다. 같은 G에 대해서는 항상 동일한
    결과이므로(방향벡터/G 가중치가 고정), cache_path에 .pt로 저장해 재사용한다.
    """
    cache_key = (id(G), w_direction_path)
    if cache_key in _DIRECTION_CACHE:
        return _DIRECTION_CACHE[cache_key]

    if cache_path is not None and os.path.exists(cache_path):
        s_direction = [t.to(device) for t in torch.load(cache_path, map_location="cpu")]
        _DIRECTION_CACHE[cache_key] = s_direction
        return s_direction

    w_direction = load_w_plus_direction(w_direction_path, device)
    s_direction = compute_s_space_direction(G, w_direction)

    if cache_path is not None:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        torch.save([t.cpu() for t in s_direction], cache_path)

    _DIRECTION_CACHE[cache_key] = s_direction
    return s_direction


# ==================================================================================
# 3. S-Space에 방향벡터 적용
# ==================================================================================

def apply_age_direction(
    s_child_list: Sequence[torch.Tensor],
    age_direction_s: Sequence[torch.Tensor],
    scalar: float,
) -> List[torch.Tensor]:
    """
    s_child에 나이 방향벡터를 scalar배 더한다. scalar > 0: 더 나이 든 방향
    (e4e/InterFaceGAN age 방향벡터의 부호 기준).

    scalar == 0.0 이면 s_child_list를 변경 없이 그대로 반환한다(하위 호환).
    """
    if scalar == 0.0:
        return list(s_child_list)
    if len(s_child_list) != len(age_direction_s):
        raise ValueError(
            f"레이어 수 불일치: s_child={len(s_child_list)}, age_direction={len(age_direction_s)}"
        )
    return [s + scalar * d.to(s.dtype) for s, d in zip(s_child_list, age_direction_s)]


def layers_up_to_resolution(G, max_resolution: int) -> int:
    """
    S-Space per-layer 리스트에서 max_resolution 이하 해상도 블록까지의
    경계 인덱스(exclusive)를 계산한다.

    주의: novel/05_gender_control.md의 layer_range=(0,6)은 W+ 공간(18개 레이어,
    W 인덱스 기준)을 가정한 값이다. 우리 파이프라인은 W+가 아니라 S-Space
    per-layer 리스트(extract_s_code_from_ws 참고)를 쓰는데, 이 리스트는 W+보다
    길다 — 각 해상도 블록마다 conv0/conv1/torgb가 "따로" 항목을 차지하기
    때문이다 (W+에서는 ToRGB와 다음 블록 Conv0가 W를 공유해서 인덱스 하나로
    묶이지만, S-Space에서는 각각 별도의 affine 출력이라 별도 항목이 된다).
    FFHQ StyleGAN2(1024 해상도, 9개 블록) 기준 실제로는 26개 항목이며,
    (0,6) 그대로 쓰면 4x4/8x8 해상도(전체 구도)만 건드리고, 성별을 결정짓는
    중간 해상도(16~64) 특징에는 거의 영향을 주지 못한다. 이 함수는 그 경계를
    실제 G 구조로부터 정확히 계산한다.
    """
    idx = 0
    for res in G.synthesis.block_resolutions:
        idx += 2 if res == 4 else 3  # res4: conv1+torgb, 그 외: conv0+conv1+torgb
        if res >= max_resolution:
            break
    return idx


def apply_known_gender(
    s_child_list: Sequence[torch.Tensor],
    gender_direction_s: Sequence[torch.Tensor],
    target_gender: str,
    strength: float = 1.5,
    layer_range: tuple = (0, 14),
) -> List[torch.Tensor]:
    """
    이미 알려진 사실(신고서상 성별 등)을 반영해 s_child를 보정한다.

    이 함수는 "성별을 선택"하는 것이 아니라, 실종 아동의 성별이 이미 확인된
    사실일 때 생성 결과가 그 사실과 일치하도록 보정하는 용도다.

    target_gender: 'male' | 'female' | 'none' (none이면 변경 없이 반환)
    layer_range: 성별을 결정짓는 중간 해상도(대략 4~64px) 특징까지 포함하도록
        기본값을 (0, 14)로 잡았다 (FFHQ StyleGAN2 기준 해상도 64까지).
        정확한 경계가 필요하면 layers_up_to_resolution(G, max_resolution)으로
        직접 계산해서 넘길 것. 너무 높은 해상도(256 이상)까지 포함하면 피부
        질감/색감 등 미세 디테일까지 바뀔 수 있어 기본값에서는 제외했다.
    """
    if target_gender not in ("male", "female", "none"):
        raise ValueError(f"target_gender는 'male'/'female'/'none' 중 하나여야 합니다: {target_gender}")
    if target_gender == "none":
        return list(s_child_list)
    if len(s_child_list) != len(gender_direction_s):
        raise ValueError(
            f"레이어 수 불일치: s_child={len(s_child_list)}, gender_direction={len(gender_direction_s)}"
        )

    start_layer, end_layer = layer_range
    sign = -1.0 if target_gender == "male" else 1.0  # gender.npy 기준 부호 (novel/05 문서와 동일)

    out = []
    for i, (s, d) in enumerate(zip(s_child_list, gender_direction_s)):
        if start_layer <= i < end_layer:
            out.append(s + sign * strength * d.to(s.dtype))
        else:
            out.append(s)
    return out


# ==================================================================================
# 4. 나이 캘리브레이션 ("나이 차이(년)" <-> "스칼라")
# ==================================================================================

@dataclass
class AgeCalibration:
    """
    scalar와 실제 나이 변화(년) 사이의 관계를 나타내는 1차 캘리브레이션 곡선.

        delta_age_years ≈ slope * scalar + intercept

    calibrate_age_direction.py가 InsightFace 나이 추정 결과로 slope/intercept를
    피팅하여 저장한다. 이 클래스는 그 결과를 로드해 반대 방향
    (년 -> scalar)으로 변환하는 데 쓰인다.
    """

    slope: float
    intercept: float
    num_samples: int = 0
    scalar_range: Optional[List[float]] = None

    def years_to_scalar(self, delta_age_years: float) -> float:
        """'실종 당시 나이'와 '현재 추정 나이'의 차이(년)를 입력받아 스칼라를 반환."""
        if abs(self.slope) < 1e-8:
            raise ValueError("캘리브레이션 slope가 0에 가까워 역변환할 수 없습니다.")
        return (delta_age_years - self.intercept) / self.slope

    def scalar_to_years(self, scalar: float) -> float:
        return self.slope * scalar + self.intercept

    @classmethod
    def load(cls, path: str) -> "AgeCalibration":
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"캘리브레이션 파일이 없습니다: {path}\n"
                f"  calibrate_age_direction.py를 먼저 실행하세요 (GPU + InsightFace 필요)."
            )
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            slope=data["slope"],
            intercept=data["intercept"],
            num_samples=data.get("num_samples", 0),
            scalar_range=data.get("scalar_range"),
        )

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "slope": self.slope,
                    "intercept": self.intercept,
                    "num_samples": self.num_samples,
                    "scalar_range": self.scalar_range,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

    @classmethod
    def fit(cls, scalars: Sequence[float], delta_ages: Sequence[float]) -> "AgeCalibration":
        """(scalar, 실측 나이변화) 쌍들로부터 1차 회귀로 캘리브레이션을 피팅한다."""
        scalars = np.asarray(scalars, dtype=np.float64)
        delta_ages = np.asarray(delta_ages, dtype=np.float64)
        slope, intercept = np.polyfit(scalars, delta_ages, deg=1)
        return cls(
            slope=float(slope),
            intercept=float(intercept),
            num_samples=len(scalars),
            scalar_range=[float(scalars.min()), float(scalars.max())],
        )


# ==================================================================================
# 5. 경로 기본값 (다른 스크립트에서 공통으로 사용)
# ==================================================================================

class DirectionPaths:
    AGE_W = "./e4e/editings/interfacegan_directions/age.pt"
    GENDER_W = "./pretrained_models/gender.npy"
    AGE_S_CACHE = "./pretrained_models/age_direction_s.pt"
    GENDER_S_CACHE = "./pretrained_models/gender_direction_s.pt"
    AGE_CALIBRATION = "./pretrained_models/age_calibration.json"
