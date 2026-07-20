"""
verify_age_gender_directions.py
=================================
나이/성별 방향벡터(age_gender_utils.py)가 실제로 잘 작동하는지 눈으로 확인하기
위한 간단한 검증 스크립트.

- 부모 이미지 한 쌍으로 s_child를 만든 뒤,
  1) 나이 스칼라를 0, +1, +2, ... 로 늘려가며 생성한 이미지를 가로로 나열
  2) 성별을 none / male / female 로 바꿔가며 생성한 이미지를 가로로 나열
  하여 하나의 grid 이미지로 저장한다.

사용법:
    python verify_age_gender_directions.py \\
        --checkpoint ./checkpoints_v3_final/split_fusion_best6.pt \\
        --father ./data/t1/t1f.png \\
        --mother ./data/t1/t1m.png \\
        --out_dir ./output/direction_check
"""

import os
import sys
import argparse

import torch
from torchvision import transforms
from PIL import Image

sys.path.append("stylegan2")

from evaluate_v2 import EvalConfig, load_genex_models, tensor2im
from s_space import extract_s_code_from_ws, unflatten_s_code
from age_gender_utils import (
    get_s_space_direction,
    apply_age_direction,
    apply_known_gender,
    layers_up_to_resolution,
    DirectionPaths,
)


def make_grid(images, labels, font_size=14):
    """이미지 리스트를 가로로 이어붙이고 위에 라벨을 그린다."""
    from PIL import ImageDraw

    w, h = images[0].size
    label_h = 24
    grid = Image.new("RGB", (w * len(images), h + label_h), "white")
    draw = ImageDraw.Draw(grid)
    for i, (img, label) in enumerate(zip(images, labels)):
        grid.paste(img, (i * w, label_h))
        draw.text((i * w + 8, 4), label, fill="black")
    return grid


def main(args):
    device = EvalConfig.DEVICE
    transform = transforms.Compose([
        transforms.Resize((EvalConfig.IMG_SIZE, EvalConfig.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    e4e, G, fusion, s_dims = load_genex_models(args.checkpoint, device)

    img_f = transform(Image.open(args.father).convert("RGB")).unsqueeze(0).to(device)
    img_m = transform(Image.open(args.mother).convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        _, w_f = e4e(img_f, randomize_noise=False, return_latents=True)
        _, w_m = e4e(img_m, randomize_noise=False, return_latents=True)
        s_f = extract_s_code_from_ws(G, w_f)
        s_m = extract_s_code_from_ws(G, w_m)
        s_child_flat = fusion(s_f.flat, s_m.flat)
        s_child_base = unflatten_s_code(s_child_flat, s_dims)

        os.makedirs(args.out_dir, exist_ok=True)

        # --- 1. 나이 스칼라 스윕 ---
        print("나이 방향벡터 로드 중...")
        age_direction_s = get_s_space_direction(
            G, args.age_direction_path, device, cache_path=DirectionPaths.AGE_S_CACHE
        )

        scalars = [float(s) for s in range(0, args.max_age_scalar + 1)]
        age_images, age_labels = [], []
        for scalar in scalars:
            s_edited = apply_age_direction(s_child_base, age_direction_s, scalar)
            img = G.synthesis(ws=None, styles=s_edited, noise_mode="const")
            age_images.append(tensor2im(img[0]))
            age_labels.append(f"age +{scalar:.0f}")
        age_grid = make_grid(age_images, age_labels)
        age_path = os.path.join(args.out_dir, "age_sweep.png")
        age_grid.save(age_path)
        print(f"  저장됨: {age_path}")

        # --- 2. 성별 스윕 ---
        print("성별 방향벡터 로드 중...")
        gender_direction_s = get_s_space_direction(
            G, args.gender_direction_path, device, cache_path=DirectionPaths.GENDER_S_CACHE
        )
        gender_layer_end = layers_up_to_resolution(G, args.gender_max_resolution)
        print(f"  적용 레이어 범위: (0, {gender_layer_end}) (해상도 <= {args.gender_max_resolution}px)")

        gender_images, gender_labels = [], []
        for gender in ["none", "male", "female"]:
            s_edited = apply_known_gender(
                s_child_base, gender_direction_s, gender,
                strength=args.gender_strength, layer_range=(0, gender_layer_end)
            )
            img = G.synthesis(ws=None, styles=s_edited, noise_mode="const")
            gender_images.append(tensor2im(img[0]))
            gender_labels.append(f"gender={gender}")
        gender_grid = make_grid(gender_images, gender_labels)
        gender_path = os.path.join(args.out_dir, "gender_sweep.png")
        gender_grid.save(gender_path)
        print(f"  저장됨: {gender_path}")

    print("\n검증 완료. age_sweep.png에서 오른쪽으로 갈수록 나이가 들어 보이는지, "
          "gender_sweep.png에서 male/female 이미지가 시각적으로 구분되는지 확인하세요.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="나이/성별 방향벡터 시각 검증 스크립트")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="학습된 SplitFusion 체크포인트 경로 (.pt)")
    parser.add_argument("--father", type=str, required=True, help="아버지 이미지 경로")
    parser.add_argument("--mother", type=str, required=True, help="어머니 이미지 경로")
    parser.add_argument("--out_dir", type=str, default="./output/direction_check",
                        help="결과 grid 이미지 저장 폴더")
    parser.add_argument("--age_direction_path", type=str, default=DirectionPaths.AGE_W)
    parser.add_argument("--gender_direction_path", type=str, default=DirectionPaths.GENDER_W)
    parser.add_argument("--gender_strength", type=float, default=1.5)
    parser.add_argument("--gender_max_resolution", type=int, default=64,
                         help="성별 보정을 적용할 최대 해상도 (기본: 64px)")
    parser.add_argument("--max_age_scalar", type=int, default=4,
                        help="0부터 이 값까지 정수 스칼라로 나이를 늘려가며 생성 (기본 4 -> 0,1,2,3,4)")
    args = parser.parse_args()
    main(args)
