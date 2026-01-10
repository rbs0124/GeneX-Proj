# evaluate_single.py
# 개별 이미지 평가 스크립트
# 부모 이미지 2개와 생성된 자녀 이미지를 주면 평가합니다

import os
import sys
import argparse
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import inception_v3, Inception_V3_Weights
from PIL import Image
import numpy as np

# 경로 설정
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
E4E_PATH = os.path.join(PROJECT_ROOT, 'e4e')
if E4E_PATH not in sys.path:
    sys.path.insert(0, E4E_PATH)
if 'stylegan2' not in sys.path:
    sys.path.append('stylegan2')

from my_models import InheritanceMLP
from stylegan2 import legacy
from models.psp import pSp
from criteria.id_loss import IDLoss
import lpips


class InceptionFeatureExtractor:
    """FID 계산용 InceptionV3 특징 추출기"""
    
    def __init__(self, device):
        self.device = device
        self.inception = inception_v3(
            weights=Inception_V3_Weights.DEFAULT,
            aux_logits=True,
        ).to(device)
        self.inception.aux_logits = False
        self.inception.fc = nn.Identity()
        self.inception.eval()
        for param in self.inception.parameters():
            param.requires_grad = False
    
    @torch.no_grad()
    def extract_features(self, images):
        """이미지에서 Inception 특징 추출"""
        # [-1, 1] 범위를 [0, 1]로 변환 후 299x299로 리사이즈
        images = (images.clamp(-1, 1) + 1) / 2
        images = F.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)
        return self.inception(images)


def calculate_fid_single(real_features, pred_features):
    """
    단일 이미지 쌍에 대한 FID 근사값 계산
    실제로는 여러 이미지의 통계가 필요하지만, 단일 쌍에 대해서도 특징 벡터 간 거리를 계산
    """
    # 특징 벡터를 numpy로 변환
    real_feat = real_features.cpu().numpy().flatten()
    pred_feat = pred_features.cpu().numpy().flatten()
    
    # 평균과 공분산 계산 (단일 샘플이므로 분산은 0에 가까움)
    mu_real = real_feat
    mu_pred = pred_feat
    
    # 단일 샘플 FID 근사: L2 거리 사용
    # 실제 FID는 여러 샘플의 통계를 비교하지만, 단일 쌍에 대해서는 특징 벡터 간 거리로 근사
    fid_approx = np.mean((mu_real - mu_pred) ** 2)
    
    return float(fid_approx)


def load_models(e4e_path, stylegan_path, mlp_checkpoint_path, device):
    """필요한 모델들 로드"""
    print("모델 로딩 중...")
    
    # e4e 인코더
    ckpt = torch.load(e4e_path, map_location='cpu')
    opts = ckpt['opts']
    opts['checkpoint_path'] = e4e_path
    opts = argparse.Namespace(**opts)
    e4e_encoder = pSp(opts).to(device)
    e4e_encoder.eval()
    print("[OK] e4e encoder loaded")
    
    # StyleGAN2 generator
    with open(stylegan_path, 'rb') as f:
        stylegan_generator = legacy.load_network_pkl(f)['G_ema'].to(device)
        stylegan_generator.eval()
    print("[OK] StyleGAN2 generator loaded")
    
    # InheritanceMLP
    inheritance_mlp = InheritanceMLP(
        num_layers=18,
        latent_dim=512,
        hidden_dim=512,
        use_film=True,
        use_attention=True,
        dropout=0.1
    ).to(device)
    
    checkpoint = torch.load(mlp_checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        inheritance_mlp.load_state_dict(checkpoint['model_state_dict'])
    else:
        inheritance_mlp.load_state_dict(checkpoint)
    inheritance_mlp.eval()
    print("[OK] InheritanceMLP loaded")
    
    # LPIPS loss
    lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
    print("[OK] LPIPS loss loaded")
    
    # Identity loss
    id_loss_fn = IDLoss().to(device).eval()
    print("[OK] Identity loss loaded")
    
    return e4e_encoder, stylegan_generator, inheritance_mlp, lpips_fn, id_loss_fn


def load_image(image_path, transform, device):
    """이미지 로드 및 전처리"""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {image_path}")
    
    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)
    return img_tensor


def evaluate_single_images(father_path, mother_path, child_path=None, generated_child_path=None,
                           e4e_encoder=None, stylegan_generator=None, inheritance_mlp=None,
                           lpips_fn=None, id_loss_fn=None, inception_extractor=None, device=None):
    """
    개별 이미지 평가
    
    Args:
        child_path: 실제 자녀 이미지 경로 (None이면 생성된 자식만 평가)
        generated_child_path: 이미 생성된 자식 이미지 경로 (None이면 새로 생성)
    """
    
    # 이미지 전처리
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    print("\n이미지 로딩 중...")
    father_img = load_image(father_path, transform, device)
    mother_img = load_image(mother_path, transform, device)
    
    print("[OK] 부모 이미지 로드 완료")
    
    # 잠재 코드 인코딩
    print("\n잠재 코드 인코딩 중...")
    with torch.no_grad():
        _, w_father = e4e_encoder(father_img, randomize_noise=False, return_latents=True)
        _, w_mother = e4e_encoder(mother_img, randomize_noise=False, return_latents=True)
    
    # 생성된 자식 이미지 처리
    if generated_child_path is not None:
        # 이미 생성된 자식 이미지가 있는 경우
        print(f"\n생성된 자식 이미지 로드 중: {generated_child_path}")
        child_pred_img = load_image(generated_child_path, transform, device)
        
        # 생성된 자식의 W+ 인코딩
        _, w_child_pred = e4e_encoder(child_pred_img, randomize_noise=False, return_latents=True)
        print("[OK] 생성된 자식 이미지 로드 완료")
    else:
        # 새로 생성
        print("\n자녀 이미지 생성 중...")
        with torch.no_grad():
            # 생성된 자녀 예측
            w_child_pred = inheritance_mlp(w_father, w_mother)
            
            # 생성된 이미지
            child_pred_img = stylegan_generator.synthesis(w_child_pred, noise_mode='const')
            child_pred_img = F.interpolate(child_pred_img, size=(256, 256), mode='bilinear', align_corners=False)
        print("[OK] 자녀 이미지 생성 완료")
    
    # 평가 메트릭 계산
    print("\n평가 메트릭 계산 중...")
    
    results = {
        'image_paths': {
            'father': father_path,
            'mother': mother_path,
        }
    }
    
    with torch.no_grad():
        # 부모와의 유사도 계산 (핵심 평가 지표)
        father_identity_loss, _, _ = id_loss_fn(child_pred_img, father_img, father_img)
        mother_identity_loss, _, _ = id_loss_fn(child_pred_img, mother_img, mother_img)
        father_similarity = 1.0 - father_identity_loss.mean().item()
        mother_similarity = 1.0 - mother_identity_loss.mean().item()
        
        # 부모 평균과의 유사도 (두 부모의 평균 얼굴과 비교)
        parent_avg = (father_img + mother_img) / 2
        parent_avg_loss, _, _ = id_loss_fn(child_pred_img, parent_avg, parent_avg)
        parent_avg_similarity = 1.0 - parent_avg_loss.mean().item()
        
        # LPIPS로 부모와의 지각적 거리
        father_lpips = lpips_fn(child_pred_img, father_img).mean().item()
        mother_lpips = lpips_fn(child_pred_img, mother_img).mean().item()
        parent_avg_lpips = lpips_fn(child_pred_img, parent_avg).mean().item()
        
        # 잠재 공간에서 부모와의 거리 (w_child_pred는 이미 위에서 설정됨)
        with torch.no_grad():
            father_latent_dist = F.mse_loss(w_child_pred, w_father).item()
            mother_latent_dist = F.mse_loss(w_child_pred, w_mother).item()
            parent_avg_latent = (w_father + w_mother) / 2
            parent_avg_latent_dist = F.mse_loss(w_child_pred, parent_avg_latent).item()
        
        # FID Score 계산 (부모 이미지들과 생성된 자식 이미지 비교)
        # 부모 평균 이미지의 특징과 생성된 자식 이미지의 특징 비교
        parent_avg_features = inception_extractor.extract_features(parent_avg)
        child_pred_features = inception_extractor.extract_features(child_pred_img)
        fid_score_vs_parent_avg = calculate_fid_single(parent_avg_features, child_pred_features)
        
        # 아버지와의 FID
        father_features = inception_extractor.extract_features(father_img)
        fid_score_vs_father = calculate_fid_single(father_features, child_pred_features)
        
        # 어머니와의 FID
        mother_features = inception_extractor.extract_features(mother_img)
        fid_score_vs_mother = calculate_fid_single(mother_features, child_pred_features)
        
        results.update({
            'father_similarity': float(father_similarity),
            'mother_similarity': float(mother_similarity),
            'parent_avg_similarity': float(parent_avg_similarity),
            'father_lpips': float(father_lpips),
            'mother_lpips': float(mother_lpips),
            'parent_avg_lpips': float(parent_avg_lpips),
            'father_latent_distance': float(father_latent_dist),
            'mother_latent_distance': float(mother_latent_dist),
            'parent_avg_latent_distance': float(parent_avg_latent_dist),
            'fid_score_vs_father': float(fid_score_vs_father),
            'fid_score_vs_mother': float(fid_score_vs_mother),
            'fid_score_vs_parent_avg': float(fid_score_vs_parent_avg),
        })
        
        # 실제 자녀 이미지가 있으면 추가 비교
        if child_path is not None:
            child_img = load_image(child_path, transform, device)
            _, w_child_real = e4e_encoder(child_img, randomize_noise=False, return_latents=True)
            child_real_img = F.interpolate(
                stylegan_generator.synthesis(w_child_real, noise_mode='const'),
                size=(256, 256), mode='bilinear', align_corners=False
            )
            
            # 생성된 자식 vs 실제 자식 비교
            latent_distance = F.mse_loss(w_child_pred, w_child_real).item()
            lpips_score = lpips_fn(child_pred_img, child_real_img).mean().item()
            identity_loss_val, _, _ = id_loss_fn(child_pred_img, child_real_img, father_img)
            identity_similarity = 1.0 - identity_loss_val.mean().item()
            
            real_features = inception_extractor.extract_features(child_real_img)
            pred_features = inception_extractor.extract_features(child_pred_img)
            fid_score = calculate_fid_single(real_features, pred_features)
            
            results.update({
                'latent_distance': float(latent_distance),
                'lpips_score': float(lpips_score),
                'identity_similarity': float(identity_similarity),
                'fid_score': float(fid_score),
            })
            results['image_paths']['child'] = child_path
    
    print("[OK] 평가 완료")
    
    return results, child_pred_img


def main():
    parser = argparse.ArgumentParser(
        description="개별 이미지 평가 스크립트",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python evaluate_single.py --father father.jpg --mother mother.jpg --child child.jpg
  python evaluate_single.py --father father.jpg --mother mother.jpg --child child.jpg --output results.json
        """
    )
    
    parser.add_argument('--father', type=str, required=True, help='아버지 이미지 경로')
    parser.add_argument('--mother', type=str, required=True, help='어머니 이미지 경로')
    parser.add_argument('--generated_child', type=str, default=None, help='이미 생성된 자식 이미지 경로 (있으면 이걸 사용, 없으면 새로 생성)')
    parser.add_argument('--child', type=str, default=None, help='실제 자녀 이미지 경로 (선택사항, 있으면 생성된 자식과 비교)')
    parser.add_argument('--save_generated', type=str, default=None, help='생성된 자식 이미지 저장 경로 (선택사항, 새로 생성하는 경우만)')
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/best_mlp_phase1.pt',
                       help='MLP 체크포인트 경로')
    parser.add_argument('--e4e_ckpt', type=str, default='./pretrained_models/e4e_ffhq_encode.pt',
                       help='e4e 체크포인트 경로')
    parser.add_argument('--stylegan_ckpt', type=str, default='./pretrained_models/ffhq.pkl',
                       help='StyleGAN2 체크포인트 경로')
    parser.add_argument('--output', type=str, default=None,
                       help='결과를 저장할 JSON 파일 경로 (선택사항)')
    
    args = parser.parse_args()
    
    # 디바이스 설정
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"디바이스: {device}")
    
    # 모델 로드
    e4e_encoder, stylegan_generator, inheritance_mlp, lpips_fn, id_loss_fn = load_models(
        args.e4e_ckpt, args.stylegan_ckpt, args.checkpoint, device
    )
    
    # FID 계산용 Inception 모델 로드
    inception_extractor = InceptionFeatureExtractor(device)
    print("[OK] InceptionV3 (FID 계산용) loaded")
    
    # 평가 실행
    results, child_pred_img = evaluate_single_images(
        args.father, args.mother, args.child, args.generated_child,
        e4e_encoder, stylegan_generator, inheritance_mlp,
        lpips_fn, id_loss_fn, inception_extractor, device
    )
    
    # 생성된 이미지 저장 (새로 생성한 경우만)
    if args.save_generated and args.generated_child is None:
        os.makedirs(os.path.dirname(args.save_generated) if os.path.dirname(args.save_generated) else '.', exist_ok=True)
        child_pred_tensor = (child_pred_img.squeeze(0).cpu().clamp(-1, 1) + 1) / 2
        child_pred_pil = transforms.ToPILImage()(child_pred_tensor)
        child_pred_pil.save(args.save_generated)
        print(f"\n[OK] 생성된 자식 이미지 저장: {args.save_generated}")
    
    # 결과 출력
    print("\n" + "="*60)
    print("평가 결과")
    print("="*60)
    print(f"\n[부모와의 유사도] (범위: 0.0 ~ 1.0, 높을수록 좋음)")
    print(f"  Father Similarity: {results['father_similarity']:.4f} / 1.0")
    print(f"  Mother Similarity: {results['mother_similarity']:.4f} / 1.0")
    print(f"  Parent Average Similarity: {results['parent_avg_similarity']:.4f} / 1.0")
    print(f"\n[부모와의 지각적 거리 (LPIPS)] (범위: 0.0 ~ 2.0, 낮을수록 좋음)")
    print(f"  Father LPIPS: {results['father_lpips']:.6f} / 2.0")
    print(f"  Mother LPIPS: {results['mother_lpips']:.6f} / 2.0")
    print(f"  Parent Average LPIPS: {results['parent_avg_lpips']:.6f} / 2.0")
    print(f"\n[잠재 공간 거리] (범위: 0.0 ~ 무한대, 낮을수록 좋음, 일반적으로 0.0 ~ 10.0)")
    print(f"  Father Latent Distance: {results['father_latent_distance']:.6f}")
    print(f"  Mother Latent Distance: {results['mother_latent_distance']:.6f}")
    print(f"  Parent Average Latent Distance: {results['parent_avg_latent_distance']:.6f}")
    print(f"\n[FID Score] (범위: 0.0 ~ 무한대, 낮을수록 좋음, 일반적으로 0.0 ~ 1000.0)")
    print(f"  FID vs Father: {results['fid_score_vs_father']:.6f}")
    print(f"  FID vs Mother: {results['fid_score_vs_mother']:.6f}")
    print(f"  FID vs Parent Average: {results['fid_score_vs_parent_avg']:.6f}")
    
    if 'latent_distance' in results:
        print(f"\n[실제 자식과의 비교]")
        print(f"Latent Distance (낮을수록 좋음): {results['latent_distance']:.6f}")
        print(f"LPIPS Score (낮을수록 좋음): {results['lpips_score']:.6f}")
        print(f"FID Score (낮을수록 좋음): {results['fid_score']:.6f}")
        print(f"Identity Similarity (높을수록 좋음): {results['identity_similarity']:.4f}")
    print("="*60)
    
    # 결과 해석
    print("\n" + "="*60)
    print("[결과 해석 및 점수 범위]")
    print("="*60)
    
    print("\n📊 [1] Similarity (유사도)")
    print("   범위: 0.0 ~ 1.0 (높을수록 좋음)")
    print("   - 0.9 ~ 1.0: 매우 유사 (거의 동일)")
    print("   - 0.7 ~ 0.9: 높은 유사도 (매우 닮음)")
    print("   - 0.5 ~ 0.7: 보통 유사도 (일부 닮음)")
    print("   - 0.3 ~ 0.5: 낮은 유사도 (약간 닮음)")
    print("   - 0.0 ~ 0.3: 매우 낮은 유사도 (거의 다름)")
    
    avg_parent_sim = (results['father_similarity'] + results['mother_similarity']) / 2
    if avg_parent_sim > 0.7:
        print(f"   → 현재 점수: {avg_parent_sim:.3f} (높은 유사도 ✓)")
    elif avg_parent_sim > 0.5:
        print(f"   → 현재 점수: {avg_parent_sim:.3f} (보통 유사도)")
    else:
        print(f"   → 현재 점수: {avg_parent_sim:.3f} (낮은 유사도)")
    
    print("\n📊 [2] LPIPS (지각적 거리)")
    print("   범위: 0.0 ~ 2.0 (낮을수록 좋음)")
    print("   - 0.0 ~ 0.2: 매우 유사 (거의 동일)")
    print("   - 0.2 ~ 0.4: 높은 유사도 (매우 닮음)")
    print("   - 0.4 ~ 0.6: 보통 유사도 (일부 닮음)")
    print("   - 0.6 ~ 1.0: 낮은 유사도 (차이가 있음)")
    print("   - 1.0 ~ 2.0: 매우 낮은 유사도 (크게 다름)")
    
    avg_lpips = (results['father_lpips'] + results['mother_lpips']) / 2
    if avg_lpips < 0.3:
        print(f"   → 현재 점수: {avg_lpips:.3f} (높은 유사도 ✓)")
    elif avg_lpips < 0.5:
        print(f"   → 현재 점수: {avg_lpips:.3f} (보통 유사도)")
    else:
        print(f"   → 현재 점수: {avg_lpips:.3f} (낮은 유사도)")
    
    print("\n📊 [3] Latent Distance (잠재 공간 거리)")
    print("   범위: 0.0 ~ 무한대 (낮을수록 좋음)")
    print("   일반적인 범위: 0.0 ~ 10.0")
    print("   - 0.0 ~ 0.5: 매우 가까움 (거의 동일한 잠재 벡터)")
    print("   - 0.5 ~ 1.0: 가까움 (유사한 잠재 벡터)")
    print("   - 1.0 ~ 2.0: 보통 거리")
    print("   - 2.0 ~ 5.0: 먼 거리")
    print("   - 5.0 이상: 매우 먼 거리")
    
    avg_latent = (results['father_latent_distance'] + results['mother_latent_distance']) / 2
    if avg_latent < 1.0:
        print(f"   → 현재 점수: {avg_latent:.3f} (가까운 거리 ✓)")
    elif avg_latent < 2.0:
        print(f"   → 현재 점수: {avg_latent:.3f} (보통 거리)")
    else:
        print(f"   → 현재 점수: {avg_latent:.3f} (먼 거리)")
    
    print("\n📊 [4] FID Score (이미지 분포 거리)")
    print("   범위: 0.0 ~ 무한대 (낮을수록 좋음)")
    print("   일반적인 범위: 0.0 ~ 1000.0")
    print("   - 0.0 ~ 10.0: 매우 유사한 분포 (거의 동일)")
    print("   - 10.0 ~ 50.0: 유사한 분포 (매우 좋음)")
    print("   - 50.0 ~ 100.0: 보통 분포 (양호)")
    print("   - 100.0 ~ 200.0: 다른 분포 (개선 필요)")
    print("   - 200.0 이상: 매우 다른 분포 (큰 차이)")
    
    avg_fid = (results['fid_score_vs_father'] + results['fid_score_vs_mother']) / 2
    if avg_fid < 50:
        print(f"   → 현재 점수: {avg_fid:.3f} (유사한 분포 ✓)")
    elif avg_fid < 100:
        print(f"   → 현재 점수: {avg_fid:.3f} (보통 분포)")
    else:
        print(f"   → 현재 점수: {avg_fid:.3f} (다른 분포)")
    
    # 실제 자식과의 비교 (있는 경우)
    if 'latent_distance' in results:
        if results['latent_distance'] < 0.2:
            print("실제 자식과의 Latent Distance: 양호")
        else:
            print("실제 자식과의 Latent Distance: 개선 필요")
        
        if results['lpips_score'] < 0.3:
            print("실제 자식과의 LPIPS: 양호")
        else:
            print("실제 자식과의 LPIPS: 개선 필요")
        
        if results['identity_similarity'] > 0.7:
            print("실제 자식과의 Identity Similarity: 양호")
        elif results['identity_similarity'] > 0.5:
            print("실제 자식과의 Identity Similarity: 보통")
        else:
            print("실제 자식과의 Identity Similarity: 개선 필요")
    print("-" * 60)
    
    # JSON 저장
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n결과가 저장되었습니다: {args.output}")
    
    return results


if __name__ == '__main__':
    main()

