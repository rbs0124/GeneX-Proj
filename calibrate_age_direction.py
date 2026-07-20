"""
calibrate_age_direction.py
===========================
S-Space 나이 방향벡터(age_gender_utils.py)의 스칼라 값을 "실제 나이 차이(년)"로
환산하는 캘리브레이션 곡선을 만든다.

방법:
1. StyleGAN2로 랜덤 얼굴 N장을 생성한다 (z -> w -> s).
2. 각 샘플에 대해 나이 방향벡터를 여러 스칼라 값(예: -6..6)으로 적용해 이미지를
   합성한다.
3. InsightFace(buffalo_l)로 각 이미지의 추정 나이를 측정한다.
4. "스칼라"와 "scalar=0 대비 나이 변화량(년)"의 관계를 1차 회귀로 피팅해
   pretrained_models/age_calibration.json 에 저장한다.

요구 사항 (본 스크립트 실행 시에만 필요, 추론 파이프라인에는 불필요):
    pip install insightface onnxruntime-gpu   # GPU 환경
    pip install insightface onnxruntime       # CPU 전용 환경
    (최초 실행 시 buffalo_l 모델이 ~/.insightface 에 자동 다운로드됨)

사용법:
    python calibrate_age_direction.py --num_samples 200 --out_dir ./output/age_calibration
"""

import os
import sys
import argparse

import numpy as np
import torch
from tqdm import tqdm

sys.path.append("stylegan2")
from stylegan2 import legacy
from stylegan2.training.networks import Generator

from s_space import extract_s_code_from_ws, unflatten_s_code
from age_gender_utils import (
    get_s_space_direction,
    apply_age_direction,
    AgeCalibration,
    DirectionPaths,
)

try:
    import insightface
    from insightface.app import FaceAnalysis
except ImportError:
    print("❌ 오류: InsightFace가 필요합니다.")
    print("   설치 명령어: pip install insightface onnxruntime")
    sys.exit(1)


def tensor2im_np(var):
    """(-1, 1) Tensor[1,3,H,W] -> (0,255) uint8 numpy [H,W,3] (BGR, InsightFace 입력용)"""
    img = var[0].detach().cpu().numpy().transpose(1, 2, 0)
    img = ((img + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    return img[:, :, ::-1]  # RGB -> BGR


def load_generator(device):
    print("StyleGAN2 Generator 로딩 중...")
    with open("./pretrained_models/ffhq.pkl", "rb") as f:
        old_G = legacy.load_network_pkl(f)["G_ema"].to(device)
    G = Generator(
        z_dim=old_G.z_dim,
        c_dim=old_G.c_dim,
        w_dim=old_G.w_dim,
        img_resolution=old_G.img_resolution,
        img_channels=old_G.img_channels,
    ).to(device).eval()
    G.load_state_dict(old_G.state_dict())
    del old_G
    return G


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    G = load_generator(device)

    print("나이 방향벡터(S-Space) 계산/로드 중...")
    age_direction_s = get_s_space_direction(
        G, args.direction_path, device, cache_path=DirectionPaths.AGE_S_CACHE
    )

    print("InsightFace(buffalo_l) 로딩 중... (최초 실행 시 자동 다운로드)")
    face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"] if device.type == "cpu" else ["CUDAExecutionProvider", "CPUExecutionProvider"])
    face_app.prepare(ctx_id=0 if device.type == "cuda" else -1, det_size=(256, 256))

    scalars = [float(s) for s in np.linspace(-args.max_scalar, args.max_scalar, args.num_scalars)]
    os.makedirs(args.out_dir, exist_ok=True)

    all_scalars = []
    all_delta_ages = []
    skipped = 0

    with torch.no_grad():
        for sample_idx in tqdm(range(args.num_samples), desc="Calibrating"):
            z = torch.randn(1, G.z_dim, device=device)
            ws = G.mapping(z, None, truncation_psi=0.7)
            s_code = extract_s_code_from_ws(G, ws)
            s_dims = s_code.dims
            s_base_list = s_code.per_layer

            baseline_age = None
            for scalar in scalars:
                s_edited = apply_age_direction(s_base_list, age_direction_s, scalar)
                img = G.synthesis(ws=None, styles=s_edited, noise_mode="const")
                img_np = tensor2im_np(img)

                faces = face_app.get(img_np)
                if len(faces) == 0:
                    continue
                # 가장 큰 얼굴 사용
                face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                est_age = float(face.age)

                if scalar == 0.0:
                    baseline_age = est_age

                all_scalars.append(scalar)
                all_delta_ages.append(est_age)  # baseline 보정은 아래에서 일괄 처리

            if baseline_age is None:
                skipped += 1

    if len(all_scalars) < 10:
        print(f"❌ 오류: 유효한 측정치가 너무 적습니다 ({len(all_scalars)}개). "
              f"det_size, max_scalar 등을 조정해보세요.")
        return

    # 스칼라=0 근방 값들의 평균을 기준으로 delta_age(년) 계산
    scalars_arr = np.array(all_scalars)
    ages_arr = np.array(all_delta_ages)
    near_zero_mask = np.abs(scalars_arr) < (args.max_scalar / args.num_scalars)
    baseline_mean_age = ages_arr[near_zero_mask].mean() if near_zero_mask.any() else ages_arr.mean()
    delta_ages = ages_arr - baseline_mean_age

    calibration = AgeCalibration.fit(scalars_arr, delta_ages)
    calibration.save(DirectionPaths.AGE_CALIBRATION)

    print("\n" + "=" * 60)
    print("캘리브레이션 결과")
    print("=" * 60)
    print(f"  slope (년/스칼라): {calibration.slope:.4f}")
    print(f"  intercept (년): {calibration.intercept:.4f}")
    print(f"  측정치 수: {calibration.num_samples}")
    print(f"  (스킵된 샘플: {skipped}, 얼굴 미검출)")
    print(f"  저장 위치: {DirectionPaths.AGE_CALIBRATION}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(scalars_arr, delta_ages, alpha=0.3, s=10, label="측정치")
        fit_x = np.linspace(scalars_arr.min(), scalars_arr.max(), 100)
        fit_y = calibration.slope * fit_x + calibration.intercept
        ax.plot(fit_x, fit_y, color="red", label=f"fit: y={calibration.slope:.3f}x+{calibration.intercept:.3f}")
        ax.set_xlabel("age direction scalar")
        ax.set_ylabel("estimated delta age (years)")
        ax.set_title("Age Direction Calibration (InsightFace buffalo_l)")
        ax.legend()
        plot_path = os.path.join(args.out_dir, "calibration_curve.png")
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        print(f"  캘리브레이션 곡선 그래프 저장: {plot_path}")
    except ImportError:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="나이 방향벡터 스칼라 <-> 실제 나이(년) 캘리브레이션")
    parser.add_argument("--direction_path", type=str, default=DirectionPaths.AGE_W,
                        help="W+ 나이 방향벡터 경로 (.pt 또는 .npy)")
    parser.add_argument("--num_samples", type=int, default=200,
                        help="캘리브레이션에 사용할 랜덤 얼굴 샘플 수")
    parser.add_argument("--num_scalars", type=int, default=9,
                        help="샘플당 시도할 스칼라 값 개수")
    parser.add_argument("--max_scalar", type=float, default=6.0,
                        help="스칼라 탐색 범위 (-max_scalar ~ +max_scalar)")
    parser.add_argument("--out_dir", type=str, default="./output/age_calibration",
                        help="캘리브레이션 곡선 그래프 등 저장 위치")
    args = parser.parse_args()
    main(args)
