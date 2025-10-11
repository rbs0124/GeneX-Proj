# inference.py

import os
import sys
# StyleGAN2의 dnnlib 경로 추가
sys.path.append('stylegan2')

import argparse
import torch
from torchvision import transforms
from PIL import Image

# --- 기존 모듈 임포트 ---
from my_models import InheritanceMLP
from e4e.models.psp import pSp
from stylegan2 import legacy


# --- 하이퍼파라미터 및 경로 설정 (train.py와 동일) ---
class Config:
    E4E_CHECKPOINT_PATH = './pretrained_models/e4e_ffhq_encode.pt'
    STYLEGAN2_CHECKPOINT_PATH = './pretrained_models/ffhq.pkl'
    # ❗️❗️ 여기서 사용할 MLP 가중치 파일 이름을 지정하세요 ❗️❗️
    MLP_CHECKPOINT_PATH = './checkpoints/mlp_phase1_epoch_1.pt'  # 예시: 1 에포크 학습된 모델 사용

    IMG_SIZE = 256
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# === 헬퍼 함수: 모델 로드 (추론용) ===
def load_inference_models(cfg):
    print("Loading pre-trained models for inference...")

    # e4e 인코더 로드
    ckpt = torch.load(cfg.E4E_CHECKPOINT_PATH, map_location='cpu')
    opts = ckpt['opts']
    opts['checkpoint_path'] = cfg.E4E_CHECKPOINT_PATH
    opts = argparse.Namespace(**opts)
    e4e_encoder = pSp(opts).to(cfg.DEVICE)
    e4e_encoder.eval()
    print("e4e encoder loaded.")

    # StyleGAN2 생성기 로드
    with open(cfg.STYLEGAN2_CHECKPOINT_PATH, 'rb') as f:
        stylegan_generator = legacy.load_network_pkl(f)['G_ema'].to(cfg.DEVICE)
        stylegan_generator.eval()
    print("StyleGAN2 generator loaded.")

    # 학습된 상속 네트워크(MLP) 로드
    inheritance_mlp = InheritanceMLP().to(cfg.DEVICE)
    inheritance_mlp.load_state_dict(torch.load(cfg.MLP_CHECKPOINT_PATH, map_location=cfg.DEVICE))
    inheritance_mlp.eval()
    print(f"Inheritance MLP loaded from: {cfg.MLP_CHECKPOINT_PATH}")

    return e4e_encoder, stylegan_generator, inheritance_mlp


# === 이미지 처리 함수 ===
def preprocess_image(image_path, transform):
    img = Image.open(image_path).convert("RGB")
    return transform(img).unsqueeze(0).to(Config.DEVICE)


# === 메인 실행 함수 ===
def main():
    # --- 커맨드 라인 인자 설정 (age 인자 제외) ---
    parser = argparse.ArgumentParser(description="Generate a child's face from parent images.")
    parser.add_argument("--father_path", type=str, required=True, help="Path to the father's image.")
    parser.add_argument("--mother_path", type=str, required=True, help="Path to the mother's image.")
    parser.add_argument("--output_path", type=str, default="generated_child.png",
                        help="Path to save the generated image.")
    parser.add_argument("--diversity", type=float, default=0.2,
                        help="Diversity factor. Higher values create more variation (e.g., 0.1 to 0.7).")
    args = parser.parse_args()

    cfg = Config()

    # 1. 모델 로드
    e4e_encoder, stylegan_generator, inheritance_mlp = load_inference_models(cfg)

    # 2. 이미지 변환 설정
    transform = transforms.Compose([
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # 3. 부모 이미지 불러오기 및 전처리
    father_img_tensor = preprocess_image(args.father_path, transform)
    mother_img_tensor = preprocess_image(args.mother_path, transform)

    # 4. 원플로우(One-Flow) 예측 실행
    print("\n--- Generating child's face... ---")
    with torch.no_grad():
        _, w_father = e4e_encoder.forward(father_img_tensor, randomize_noise=False, return_latents=True)
        _, w_mother = e4e_encoder.forward(mother_img_tensor, randomize_noise=False, return_latents=True)
        w_child_predicted = inheritance_mlp(w_father, w_mother)

        # "다양성"을 위한 무작위 노이즈 생성 및 추가
        noise = torch.randn_like(w_child_predicted) * args.diversity
        w_child_with_diversity = w_child_predicted + noise

        # 최종 잠재 벡터로 이미지 생성
        generated_child_img_tensor = stylegan_generator.synthesis(w_child_with_diversity, noise_mode='const',
                                                                  force_fp32=True)

    # 5. 결과 이미지 저장
    generated_child_img_tensor = (generated_child_img_tensor.clamp(-1, 1) + 1) / 2
    output_image = transforms.ToPILImage()(generated_child_img_tensor.squeeze(0).cpu())
    output_image.save(args.output_path)

    print(f"\n✅ Child's face with diversity '{args.diversity}' generated and saved to: {args.output_path}")


if __name__ == '__main__':
    main()