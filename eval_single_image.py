"""
eval_single_image.py
====================
단일 이미지 쌍(한 가족)에 대한 평가 스크립트

기능:
- Kinship Score (혈연 유사도): 생성된 자녀가 부모와 얼마나 닮았는지 측정
- LPIPS (화질 유사도): 생성된 자녀와 실제 자녀(GT) 간의 시각적 유사도 측정

사용법:
    python eval_single_image.py \
        --father_path ./data/father.jpg \
        --mother_path ./data/mother.jpg \
        --generated_child_path ./output/child.png \
        --real_child_path ./data/real_child.jpg  # 선택사항
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import os
import argparse

# 라이브러리 로드
try:
    from facenet_pytorch import InceptionResnetV1, MTCNN
    import lpips
except ImportError:
    print("❌ 오류: 필요한 라이브러리가 설치되지 않았습니다.")
    print("   설치 명령어: pip install facenet-pytorch lpips")
    exit(1)


def load_image_for_lpips(path, size=256):
    """
    LPIPS용 이미지 로드 (전체 이미지 필요)
    
    Args:
        path: 이미지 경로
        size: 리사이즈 크기
    
    Returns:
        torch.Tensor: [1, C, H, W] 형태의 텐서 ([-1, 1] 범위)
    """
    if path is None or not os.path.exists(path):
        return None
    
    img = Image.open(path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        # Normalize to [-1, 1] for models
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    return transform(img).unsqueeze(0)  # [1, C, H, W]


def evaluate_single(args):
    """
    단일 이미지 쌍 평가
    
    Args:
        args: argparse.Namespace 객체 (파일 경로 포함)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("="*60)
    print("단일 이미지 평가 (MTCNN 적용)")
    print("="*60)
    print(f"⚙️  Device: {device}")

    # 1. 모델 로드
    print("\n[1/3] 모델 로딩 중 (MTCNN + FaceNet)...")
    # MTCNN: 얼굴을 찾아서 잘라주는 탐지기
    # image_size=160: FaceNet이 좋아하는 크기로 자동 리사이즈
    # margin=0: 얼굴만 타이트하게 잡음
    mtcnn = MTCNN(keep_all=False, image_size=160, margin=0, device=device)
    
    # FaceNet: 얼굴 특징 추출기
    facenet = InceptionResnetV1(pretrained='vggface2').to(device).eval()
    
    # LPIPS (실제 자녀 사진이 있을 때만 사용)
    lpips_metric = None
    if args.real_child_path and os.path.exists(args.real_child_path):
        lpips_metric = lpips.LPIPS(net='alex').to(device).eval()
    
    print("✅ 모델 로드 완료")

    # 2. 얼굴 탐지 및 임베딩 추출
    print("\n[2/3] 얼굴 탐지 및 임베딩 추출 중...")
    
    def get_embedding(path, name):
        """MTCNN을 사용하여 얼굴을 추출하고 임베딩을 반환"""
        if not os.path.exists(path):
            print(f"❌ 오류: 파일이 없습니다 - {path}")
            return None
            
        img = Image.open(path).convert("RGB")
        
        # MTCNN이 얼굴을 찾아서 잘라줌 (반환값: 텐서)
        # 만약 얼굴을 못 찾으면 None 반환
        img_cropped = mtcnn(img)
        
        if img_cropped is None:
            print(f"⚠️  {name} 사진에서 얼굴을 찾지 못했습니다! (MTCNN 실패)")
            # 비상 대책: 그냥 리사이즈해서 사용 (센터 크롭 가정)
            t = transforms.Compose([
                transforms.Resize((160, 160)),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ])
            img_cropped = t(img).to(device)
        else:
            # MTCNN은 이미 정규화된 텐서를 반환하지만 차원 추가 필요
            img_cropped = img_cropped.to(device)
            
        # 임베딩 추출
        with torch.no_grad():
            emb = facenet(img_cropped.unsqueeze(0))  # [1, 512]
        return emb

    # 각 이미지에서 임베딩 추출
    emb_f = get_embedding(args.father_path, "아버지")
    emb_m = get_embedding(args.mother_path, "어머니")
    emb_c = get_embedding(args.generated_child_path, "생성된 자녀")
    
    if emb_f is None or emb_m is None or emb_c is None:
        print("❌ 오류: 임베딩 추출 실패")
        return
    
    print("✅ 얼굴 탐지 및 임베딩 추출 완료")

    # 3. Kinship Score (Cosine Similarity)
    print("\n[3/3] 유사도 계산 중...")
    print("\n" + "="*60)
    print("🧬 [최종 유전적 유사도 (MTCNN 적용)]")
    print("="*60)
    
    with torch.no_grad():
        score_f = F.cosine_similarity(emb_c, emb_f).item()
        score_m = F.cosine_similarity(emb_c, emb_m).item()
        avg_score = (score_f + score_m) / 2

    print(f"   아버지와의 유사도: {score_f:.4f}")
    print(f"   어머니와의 유사도: {score_m:.4f}")
    print(f"   👉 평균 점수: {avg_score:.4f}")
    
    # 점수 해석 가이드
    print("\n💡 해석:")
    if avg_score > 0.4:
        print("   매우 높음 (부모님을 쏙 빼닮음)")
    elif avg_score > 0.2:
        print("   적정 (자연스러운 가족 유사도)")
    elif avg_score > 0.1:
        print("   보통 (가족 특징이 보임)")
    else:
        print("   낮음 (유사성이 적음 - 아기 사진일 경우 낮게 나올 수 있음)")

    # 4. LPIPS (화질/자연스러움) - 실제 자녀 사진이 있을 때만
    if lpips_metric is not None:
        print("\n" + "="*60)
        print("🎨 [화질 유사도 (LPIPS)]")
        print("="*60)
        
        # LPIPS용 이미지 로드 (전체 이미지 필요)
        img_gen = load_image_for_lpips(args.generated_child_path)
        img_real = load_image_for_lpips(args.real_child_path)
        
        if img_gen is not None and img_real is not None:
            img_gen = img_gen.to(device)
            img_real = img_real.to(device)
            
            # 크기를 맞춰야 함
            if img_gen.shape != img_real.shape:
                img_real = F.interpolate(
                    img_real, 
                    size=img_gen.shape[2:], 
                    mode='bilinear', 
                    align_corners=False
                )
            
            with torch.no_grad():
                lpips_val = lpips_metric(img_gen, img_real).item()
            
            print(f"   👉 점수: {lpips_val:.4f} (낮을수록 좋음)")
            
            # LPIPS 해석
            print("\n💡 점수 해석:")
            if lpips_val < 0.1:
                print("   ✅ 매우 좋음: 거의 동일한 수준")
            elif lpips_val < 0.2:
                print("   ✅ 좋음: 매우 유사함")
            elif lpips_val < 0.3:
                print("   ⚠️  보통: 어느 정도 유사함")
            else:
                print("   ❌ 낮음: 차이가 큼")
        else:
            print("   ⚠️  이미지 로드 실패")
    else:
        print("\n" + "="*60)
        print("🎨 [화질 유사도 (LPIPS)]")
        print("="*60)
        print("   ⚠️  실제 자녀(Ground Truth) 사진이 없어서 측정 생략")
        print("   💡 실제 자녀 사진 경로를 --real_child_path로 지정하면 LPIPS를 측정할 수 있습니다")

    print("\n" + "="*60)
    print("✅ 평가 완료!")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(
        description="단일 이미지 쌍(한 가족)에 대한 평가 스크립트",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  # 기본 사용 (LPIPS 없이)
  python eval_single_image.py \\
      --father_path ./data/father.jpg \\
      --mother_path ./data/mother.jpg \\
      --generated_child_path ./output/child.png

  # 실제 자녀 사진 포함 (LPIPS 측정)
  python eval_single_image.py \\
      --father_path ./data/father.jpg \\
      --mother_path ./data/mother.jpg \\
      --generated_child_path ./output/child.png \\
      --real_child_path ./data/real_child.jpg

  # Colab에서 사용
  python eval_single_image.py \\
      --father_path /content/GeneX-Proj/father.png \\
      --mother_path /content/GeneX-Proj/mother.png \\
      --generated_child_path /content/GeneX-Proj/child.png
        """
    )
    
    parser.add_argument("--father_path", type=str, required=True,
                        help="아버지 이미지 경로")
    parser.add_argument("--mother_path", type=str, required=True,
                        help="어머니 이미지 경로")
    parser.add_argument("--generated_child_path", type=str, required=True,
                        help="생성된 자녀 이미지 경로")
    parser.add_argument("--real_child_path", type=str, default=None,
                        help="실제 자녀 이미지 경로 (선택사항, LPIPS 측정용)")
    
    args = parser.parse_args()
    evaluate_single(args)


if __name__ == "__main__":
    main()

