# inference.py - Enhanced Version

import os
import sys
sys.path.append('stylegan2')

import argparse
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image

# --- 모듈 임포트 ---
from my_models import InheritanceMLP
from e4e.models.psp import pSp
from stylegan2 import legacy


# --- 설정 ---
class Config:
    E4E_CHECKPOINT_PATH = './pretrained_models/e4e_ffhq_encode.pt'
    STYLEGAN2_CHECKPOINT_PATH = './pretrained_models/ffhq.pkl'
    # 베스트 모델 또는 특정 epoch 모델 사용
    MLP_CHECKPOINT_PATH = './checkpoints/best_mlp_phase1.pt'  # 베스트 모델 권장
    
    IMG_SIZE = 256
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # MLP 설정 (train.py와 동일하게 유지)
    MLP_HIDDEN_DIM = 512
    MLP_DROPOUT = 0.1
    MLP_USE_FILM = True
    MLP_USE_ATTENTION = True


# === 모델 로드 ===
def load_inference_models(cfg, mlp_checkpoint_path=None):
    """추론용 모델 로드"""
    print("="*60)
    print("모델 로딩 중...")
    print("="*60)
    
    # 체크포인트 경로 설정
    if mlp_checkpoint_path:
        cfg.MLP_CHECKPOINT_PATH = mlp_checkpoint_path
    
    # e4e 인코더 로드 (decoder도 함께 로드됨)
    ckpt = torch.load(cfg.E4E_CHECKPOINT_PATH, map_location='cpu')
    opts = ckpt['opts']
    opts['checkpoint_path'] = cfg.E4E_CHECKPOINT_PATH
    opts = argparse.Namespace(**opts)
    e4e_encoder = pSp(opts).to(cfg.DEVICE)
    e4e_encoder.eval()
    print("[OK] e4e encoder loaded")
    
    # StyleGAN2-ada decoder 로드 (e4e encoder와 호환 가능)
    with open(cfg.STYLEGAN2_CHECKPOINT_PATH, 'rb') as f:
        stylegan_generator = legacy.load_network_pkl(f)['G_ema'].to(cfg.DEVICE)
        stylegan_generator.eval()
    print("[OK] StyleGAN2-ada generator loaded")

    # 학습된 상속 네트워크(MLP) 로드
    inheritance_mlp = InheritanceMLP(
        num_layers=18,
        latent_dim=512,
        hidden_dim=cfg.MLP_HIDDEN_DIM,
        use_film=cfg.MLP_USE_FILM,
        use_attention=cfg.MLP_USE_ATTENTION,
        dropout=cfg.MLP_DROPOUT
    ).to(cfg.DEVICE)
    
    # 체크포인트 로드 (전체 체크포인트 또는 state_dict만)
    checkpoint = torch.load(cfg.MLP_CHECKPOINT_PATH, map_location=cfg.DEVICE)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        inheritance_mlp.load_state_dict(checkpoint['model_state_dict'])
        print(f"[OK] InheritanceMLP loaded from: {cfg.MLP_CHECKPOINT_PATH}")
        print(f"  - Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"  - Val Loss: {checkpoint.get('val_loss', 'N/A'):.4f}" if 'val_loss' in checkpoint else "")
    else:
        inheritance_mlp.load_state_dict(checkpoint)
        print(f"[OK] InheritanceMLP loaded from: {cfg.MLP_CHECKPOINT_PATH}")
    
    inheritance_mlp.eval()
    print("="*60)

    return e4e_encoder, stylegan_generator, inheritance_mlp


# === 이미지 처리 ===
def preprocess_image(image_path, transform, device):
    """이미지 로드 및 전처리"""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {image_path}")
    
    img = Image.open(image_path).convert("RGB")
    return transform(img).unsqueeze(0).to(device)


def tensor_to_image(tensor):
    """[-1, 1] 범위의 텐서를 [0, 1] 범위로 변환"""
    return (tensor.clamp(-1, 1) + 1) / 2


# === 메인 실행 함수 ===
def main():
    parser = argparse.ArgumentParser(
        description="부모 얼굴 이미지로부터 자녀 얼굴을 생성합니다.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python inference.py --father_path father.jpg --mother_path mother.jpg --output_path child.png
  python inference.py --father_path father.jpg --mother_path mother.jpg --diversity 0.3 --num_samples 5
  python inference.py --father_path father.jpg --mother_path mother.jpg --checkpoint ./checkpoints/mlp_phase1_epoch_10.pt
        """
    )
    
    # 필수 인자
    parser.add_argument("--father_path", type=str, required=True, 
                        help="아버지 이미지 경로")
    parser.add_argument("--mother_path", type=str, required=True, 
                        help="어머니 이미지 경로")
    
    # 선택 인자
    parser.add_argument("--output_path", type=str, default="generated_child.png",
                        help="생성된 이미지 저장 경로 (기본: generated_child.png)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="사용할 MLP 체크포인트 경로 (기본: best_mlp_phase1.pt)")
    parser.add_argument("--diversity", type=float, default=0.0,
                        help="다양성 계수 (0.0~1.0, 기본: 0.0). 높을수록 변화가 큼")
    parser.add_argument("--num_samples", type=int, default=1,
                        help="생성할 샘플 수 (기본: 1). 여러 개 생성 시 그리드로 저장")
            parser.add_argument("--truncation_psi", type=float, default=0.8,
                        help="Truncation psi 값 (0.5~1.0, 기본: 0.8). 낮을수록 더 안정적이지만 덜 다양함")
            parser.add_argument("--use_style_mixing", action='store_true',
                               help="Style Mixing 기법 사용 (다양성 확보)")
            parser.add_argument("--style_mixing_prob", type=float, default=0.5,
                               help="Style Mixing 확률 (0.0~1.0, 기본: 0.5)")
            parser.add_argument("--use_dynamic_weights", action='store_true', default=True,
                               help="동적 레이어 가중치 사용 (부모 조합에 따라 자동 조절, 기본: True)")
    parser.add_argument("--save_comparison", action='store_true',
                        help="부모-자녀 비교 이미지 저장 여부")
    
    args = parser.parse_args()
    
    # 설정
    cfg = Config()
    
    print("\n" + "="*60)
    print("GeneX-Proj: 자녀 얼굴 생성")
    print("="*60)
    print(f"디바이스: {cfg.DEVICE}")
    
    # 1. 모델 로드
    e4e_encoder, stylegan_generator, inheritance_mlp = load_inference_models(cfg, args.checkpoint)
    
    # 2. 이미지 변환 설정
    transform = transforms.Compose([
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # 3. 부모 이미지 로드
    print("\n부모 이미지 로딩 중...")
    try:
        father_img = preprocess_image(args.father_path, transform, cfg.DEVICE)
        mother_img = preprocess_image(args.mother_path, transform, cfg.DEVICE)
        print(f"[OK] 아버지: {args.father_path}")
        print(f"[OK] 어머니: {args.mother_path}")
    except FileNotFoundError as e:
        print(f"오류: {e}")
        return
    
    # 4. 자녀 얼굴 생성
    print(f"\n자녀 얼굴 생성 중... (샘플 수: {args.num_samples}, 다양성: {args.diversity})")
    
    with torch.no_grad():
        # W+ 인코딩
        _, w_father = e4e_encoder(father_img, randomize_noise=False, return_latents=True)
        _, w_mother = e4e_encoder(mother_img, randomize_noise=False, return_latents=True)
        
        # 평균 latent 계산 (truncation을 위한 기준점)
        # StyleGAN2의 평균 latent는 보통 0에 가깝지만, 실제 데이터의 평균을 사용하는 것이 더 안전
        mean_latent = (w_father.mean(dim=0, keepdim=True) + w_mother.mean(dim=0, keepdim=True)) / 2
        
        # 여러 샘플 생성
        generated_children = []
        
               for i in range(args.num_samples):
                   # 자녀 W+ 예측 (동적 가중치 및 Style Mixing 옵션 적용)
                   w_child_pred = inheritance_mlp(
                       w_father, w_mother,
                       use_dynamic_weights=args.use_dynamic_weights,
                       use_style_mixing=args.use_style_mixing,
                       style_mixing_prob=args.style_mixing_prob
                   )
            
            # 다양성 추가 (확률적 출력이 아닌 경우 노이즈로 다양성 부여)
            if args.diversity > 0:
                noise = torch.randn_like(w_child_pred) * args.diversity * 0.1  # 스케일 조정
                w_child_final = w_child_pred + noise
            else:
                w_child_final = w_child_pred
            
            # Truncation 적용 (이미지 품질 개선)
            # truncation_psi: 0.7-0.9 권장 (낮을수록 더 안정적, 높을수록 더 다양)
            truncation_psi = args.truncation_psi
            w_child_final = mean_latent + truncation_psi * (w_child_final - mean_latent)
            
            # W+ latent 정규화 (안정성 향상)
            w_child_final = w_child_final.clamp(-2.0, 2.0)
            
            # 이미지 생성 (stylegan2-ada synthesis는 텐서를 직접 받음)
            child_img = stylegan_generator.synthesis(w_child_final, noise_mode='const')
            
            # 이미지 정규화 및 후처리
            # StyleGAN2 출력은 [-1, 1] 범위이므로 [0, 1]로 변환
            child_img = (child_img + 1) / 2
            child_img = child_img.clamp(0, 1)
            
            # 256x256으로 리사이즈 (더 나은 품질을 위해 bicubic 사용)
            child_img = F.interpolate(child_img, size=(cfg.IMG_SIZE, cfg.IMG_SIZE), 
                                     mode='bicubic', align_corners=False)
            child_img = child_img.clamp(0, 1)
            
            generated_children.append(child_img)
        
        # 결과 저장
        if args.num_samples == 1:
            # 단일 이미지 저장 (이미 [0, 1] 범위)
            child_img = generated_children[0]
            output_image = transforms.ToPILImage()(child_img.squeeze(0).cpu())
            output_image.save(args.output_path)
            print(f"\n✅ 생성 완료: {args.output_path}")
            
        else:
            # 여러 샘플을 그리드로 저장 (이미 [0, 1] 범위)
            children_grid = torch.cat(generated_children, dim=0)
            
            # 그리드 저장
            grid_path = args.output_path.replace('.png', '_grid.png')
            save_image(children_grid, grid_path, nrow=min(4, args.num_samples), padding=2)
            print(f"\n✅ {args.num_samples}개 샘플 생성 완료: {grid_path}")
        
        # 비교 이미지 저장 (선택)
        if args.save_comparison:
            # 부모 이미지도 [0, 1] 범위로 변환 (전처리에서 [-1, 1]로 정규화되었으므로)
            father_img_normalized = tensor_to_image(father_img)
            mother_img_normalized = tensor_to_image(mother_img)
            child_img_normalized = generated_children[0]  # 이미 [0, 1] 범위
            
            comparison = torch.cat([
                father_img_normalized,
                mother_img_normalized,
                child_img_normalized  # 첫 번째 샘플
            ], dim=0)
            
            comparison_path = args.output_path.replace('.png', '_comparison.png')
            save_image(comparison, comparison_path, nrow=3, padding=2)
            print(f"✅ 비교 이미지 저장: {comparison_path}")
    
    print("\n" + "="*60)
    print("생성 완료!")
    print("="*60)


if __name__ == '__main__':
    main()