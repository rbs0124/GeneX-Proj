"""
evaluate_v2.py
==============
GeneX v2.0 평가 스크립트 (CSV 지원 버전)

기능:
1. validation_aligned_map.csv 파일을 읽어 부모-자녀 쌍을 로드
2. GeneX 모델로 자녀 생성
3. Kinship Score (Cosine Similarity) 및 LPIPS(GT 존재 시) 측정

사용법:
    python evaluate_v2.py \
        --checkpoint ./checkpoints_v3_final/split_fusion_best.pt \
        --csv_path ./data/validation_aligned_map.csv \
        --out_dir ./output/eval_results
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# 외부 라이브러리 (설치 필요: pip install facenet-pytorch lpips)
try:
    from facenet_pytorch import InceptionResnetV1
    import lpips
except ImportError:
    print("❌ 오류: 평가를 위해 'facenet-pytorch'와 'lpips' 라이브러리가 필요합니다.")
    print("   설치 명령어: pip install facenet-pytorch lpips")
    sys.exit(1)

# 프로젝트 모듈
sys.path.append("stylegan2")
from stylegan2 import legacy
from e4e.models.psp import pSp
from stylegan2.training.networks import Generator  # 수정된 networks.py 사용

from s_space import extract_s_code_from_ws, unflatten_s_code
from my_models_v2 import SplitFusionBlock, SplitSpec

# ==================================================================================
# 설정 및 모델 로드
# ==================================================================================

class EvalConfig:
    E4E_CKPT = "./pretrained_models/e4e_ffhq_encode.pt"
    STYLEGAN_CKPT = "./pretrained_models/ffhq.pkl"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    IMG_SIZE = 256


def load_genex_models(fusion_ckpt_path, device):
    """GeneX 파이프라인(e4e, StyleGAN, Fusion) 로드"""
    print("[1/3] GeneX 모델 로딩 중...")
    
    # 1. e4e Encoder
    print("  - Loading e4e encoder...")
    ckpt = torch.load(EvalConfig.E4E_CKPT, map_location="cpu")
    opts = ckpt["opts"]
    opts["checkpoint_path"] = EvalConfig.E4E_CKPT
    opts = argparse.Namespace(**opts)
    e4e = pSp(opts).to(device).eval()
    
    # 2. StyleGAN2 Generator (수정된 networks.py 적용 - "뇌 이식" 방식)
    print("  - Loading StyleGAN2 generator...")
    with open(EvalConfig.STYLEGAN_CKPT, "rb") as f:
        old_G = legacy.load_network_pkl(f)["G_ema"].to(device)
    
    print("  - Constructing new Generator from local networks.py...")
    new_G = Generator(
        z_dim=old_G.z_dim,
        c_dim=old_G.c_dim,
        w_dim=old_G.w_dim,
        img_resolution=old_G.img_resolution,
        img_channels=old_G.img_channels,
    ).to(device).eval()
    new_G.load_state_dict(old_G.state_dict())
    del old_G
    print("  - [OK] Weights transferred to the modified Generator!")

    # 3. Fusion Model
    print(f"  - Loading Fusion Model from {fusion_ckpt_path}...")
    fusion_ckpt = torch.load(fusion_ckpt_path, map_location="cpu")
    
    # SplitSpec 로드
    if "split" in fusion_ckpt:
        split_dict = fusion_ckpt["split"]
        split = SplitSpec(
            coarse_layers=tuple(split_dict["coarse_layers"]),
            medium_layers=tuple(split_dict["medium_layers"]),
            fine_layers=tuple(split_dict["fine_layers"]),
        )
    else:
        split = SplitSpec()  # Default
        print("  ⚠️  체크포인트에 split 정보가 없어 기본값을 사용합니다.")
    
    s_dims = fusion_ckpt.get("s_dims", None)
    if s_dims is None:
        raise ValueError("체크포인트에 s_dims가 없습니다.")
    
    fusion = SplitFusionBlock(s_dims=s_dims, split=split).to(device).eval()
    fusion.load_state_dict(fusion_ckpt["model_state_dict"])
    epoch = fusion_ckpt.get("epoch", "N/A")
    print(f"  - [OK] SplitFusionBlock loaded (Epoch: {epoch})")
    
    return e4e, new_G, fusion, s_dims


def load_metrics_models(device):
    """평가용 모델 로드 (FaceNet, LPIPS)"""
    print("[2/3] 평가 지표 모델 로딩 중...")
    
    # Kinship Score용 FaceNet (vggface2 pre-trained)
    print("  - Loading FaceNet (InceptionResnetV1)...")
    facenet = InceptionResnetV1(pretrained='vggface2').to(device).eval()
    
    # Image Quality용 LPIPS (alex backbone)
    print("  - Loading LPIPS metric...")
    lpips_metric = lpips.LPIPS(net='alex').to(device).eval()
    
    print("  - [OK] Metric models loaded")
    return facenet, lpips_metric


# ==================================================================================
# 유틸리티
# ==================================================================================

def tensor2im(var):
    """(-1, 1) Tensor -> (0, 255) PIL Image"""
    var = var.cpu().detach().transpose(0, 2).transpose(0, 1).numpy()
    var = ((var + 1) / 2)
    var[var < 0] = 0
    var[var > 1] = 1
    var = var * 255
    return Image.fromarray(var.astype('uint8'))


def group_s_code_by_blocks(G, s_code_per_layer):
    """리스트 형태의 S-code를 StyleGAN 입력 포맷으로 변환"""
    return s_code_per_layer


# ==================================================================================
# 메인 평가 로직
# ==================================================================================

def evaluate(args):
    device = EvalConfig.DEVICE
    
    # 1. 모델 로드
    e4e, G, fusion, s_dims = load_genex_models(args.checkpoint, device)
    facenet, lpips_metric = load_metrics_models(device)
    
    # 2. CSV 데이터 로드
    print("[3/3] 테스트 데이터셋 로딩 중...")
    if not os.path.exists(args.csv_path):
        print(f"❌ 오류: CSV 파일을 찾을 수 없습니다: {args.csv_path}")
        return
    
    df = pd.read_csv(args.csv_path)
    
    # 테스트용으로 일부만 사용할 경우 (옵션)
    if args.limit > 0:
        df = df.head(args.limit)
        print(f"  - [INFO] 테스트 샘플 수 제한: {args.limit}개")
    
    print(f"  - [OK] CSV 데이터셋 로드 완료: {len(df)}개 샘플")
    
    transform = transforms.Compose([
        transforms.Resize((EvalConfig.IMG_SIZE, EvalConfig.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    scores = {
        "kin_f": [],
        "kin_m": [],
        "lpips": [],
        "sim_gt": []  # KinStyle 방식: 생성 자녀 vs 실제 자녀 (GT Similarity)
    }
    
    print("\n" + "="*60)
    print("평가 시작...")
    print("="*60)
    
    with torch.no_grad():
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
            # CSV 경로 처리
            # CSV의 경로가 './data/...'로 시작하면 data_root를 기준으로 처리
            f_path = row['father_path']
            m_path = row['mother_path']
            c_path = row['child_path']
            
            # 경로 보정 (상대 경로 처리)
            # './' 제거 후 data_root와 결합
            if f_path.startswith('./'):
                f_path = f_path[2:]  # './' 제거
            if m_path.startswith('./'):
                m_path = m_path[2:]
            if c_path.startswith('./'):
                c_path = c_path[2:]
            
            # data_root와 결합
            f_path = os.path.join(args.data_root, f_path) if args.data_root != "." else f_path
            m_path = os.path.join(args.data_root, m_path) if args.data_root != "." else m_path
            c_path = os.path.join(args.data_root, c_path) if args.data_root != "." else c_path
            
            # Windows 경로 구분자 정규화
            f_path = f_path.replace('\\', '/')
            m_path = m_path.replace('\\', '/')
            c_path = c_path.replace('\\', '/')
            
            # 파일 존재 확인
            if not os.path.exists(f_path) or not os.path.exists(m_path):
                print(f"  ⚠️  파일을 찾을 수 없어 스킵: {f_path} 또는 {m_path}")
                continue
            
            # 이미지 로드
            try:
                img_f = transform(Image.open(f_path).convert("RGB")).unsqueeze(0).to(device)
                img_m = transform(Image.open(m_path).convert("RGB")).unsqueeze(0).to(device)
            except Exception as e:
                print(f"  ⚠️  이미지 로드 실패 (스킵): {e}")
                continue
            
            # GT Child 로드 (LPIPS용)
            has_gt = os.path.exists(c_path)
            if has_gt:
                try:
                    img_c_real = transform(Image.open(c_path).convert("RGB")).unsqueeze(0).to(device)
                except Exception as e:
                    has_gt = False
                    print(f"  ⚠️  GT 자녀 이미지 로드 실패: {e}")

            # --- Generation ---
            _, w_f = e4e(img_f, randomize_noise=False, return_latents=True)
            _, w_m = e4e(img_m, randomize_noise=False, return_latents=True)
            
            s_f = extract_s_code_from_ws(G, w_f)
            s_m = extract_s_code_from_ws(G, w_m)
            
            s_child_flat = fusion(s_f.flat, s_m.flat)
            s_child_list = unflatten_s_code(s_child_flat, s_dims)
            
            # 나이 조절: Coarse Layer (0~6번)를 부모 얼굴형과 섞기
            if args.age_factor > 0.0:
                s_f_list = unflatten_s_code(s_f.flat, s_dims)
                s_m_list = unflatten_s_code(s_m.flat, s_dims)
                
                # Coarse Layer (0~6번) 교체
                age_factor = args.age_factor
                for i in range(min(7, len(s_child_list))):  # 최대 7개 레이어 (Coarse)
                    # 아빠와 엄마의 얼굴형 평균
                    parent_structure = (s_f_list[i] + s_m_list[i]) / 2
                    # 아기 얼굴형에 부모 얼굴형 섞기
                    s_child_list[i] = s_child_list[i] * (1 - age_factor) + parent_structure * age_factor
            
            s_child_grouped = group_s_code_by_blocks(G, s_child_list)
            img_c_gen = G.synthesis(ws=None, styles=s_child_grouped, noise_mode='const')
            
            # 결과 저장 (파일명: family_id_idx.png)
            family_id = row.get('family_id', idx)
            save_name = f"{family_id}_{idx}.png"
            tensor2im(img_c_gen[0]).save(os.path.join(args.out_dir, save_name))
            
            # --- Metrics ---
            # Kinship (Cosine Sim)
            # FaceNet 입력은 (0, 1) 범위, 160x160 크기
            face_f = F.interpolate((img_f + 1) / 2, (160, 160), mode='bilinear', align_corners=False)
            face_m = F.interpolate((img_m + 1) / 2, (160, 160), mode='bilinear', align_corners=False)
            face_c = F.interpolate((img_c_gen + 1) / 2, (160, 160), mode='bilinear', align_corners=False)
            
            emb_f = facenet(face_f)
            emb_m = facenet(face_m)
            emb_c = facenet(face_c)
            
            scores["kin_f"].append(F.cosine_similarity(emb_c, emb_f).item())
            scores["kin_m"].append(F.cosine_similarity(emb_c, emb_m).item())
            
            # LPIPS 및 GT Similarity (KinStyle 방식)
            if has_gt:
                # LPIPS는 두 이미지의 크기가 정확히 같아야 함
                # img_c_gen과 img_c_real의 크기를 맞춤
                gen_h, gen_w = img_c_gen.shape[2], img_c_gen.shape[3]
                real_h, real_w = img_c_real.shape[2], img_c_real.shape[3]
                
                if gen_h != real_h or gen_w != real_w:
                    # 생성된 이미지 크기에 맞춰 실제 이미지 리사이즈
                    img_c_real_resized = F.interpolate(
                        img_c_real, 
                        size=(gen_h, gen_w), 
                        mode='bilinear', 
                        align_corners=False
                    )
                else:
                    img_c_real_resized = img_c_real
                
                # LPIPS 계산 (입력은 [-1, 1] 범위여야 함)
                val_lpips = lpips_metric(img_c_gen, img_c_real_resized).item()
                scores["lpips"].append(val_lpips)
                
                # KinStyle 방식: 실제 자녀와의 코사인 유사도 (GT Similarity)
                # 실제 자녀 이미지도 FaceNet으로 임베딩 추출
                face_c_real = F.interpolate((img_c_real + 1) / 2, (160, 160), mode='bilinear', align_corners=False)
                emb_c_real = facenet(face_c_real)
                
                # 생성된 자녀와 실제 자녀 간의 코사인 유사도
                sim_gt = F.cosine_similarity(emb_c, emb_c_real).item()
                scores["sim_gt"].append(sim_gt)

    # ==================================================================================
    # 결과 리포트
    # ==================================================================================
    num_samples = len(scores["kin_f"])
    if num_samples == 0:
        print("\n❌ 오류: 평가할 수 있는 샘플이 없습니다.")
        return
    
    avg_sim_f = np.mean(scores["kin_f"])
    avg_sim_m = np.mean(scores["kin_m"])
    avg_sim_total = (avg_sim_f + avg_sim_m) / 2
    
    std_sim_f = np.std(scores["kin_f"])
    std_sim_m = np.std(scores["kin_m"])
    
    print("\n" + "="*60)
    print("  Evaluation Results (GeneX v2.0 - CSV Mode)")
    print("="*60)
    print(f"Evaluated Pairs: {num_samples}")
    print(f"\n[Kinship Similarity]")
    print(f"  Father: {avg_sim_f:.4f} ± {std_sim_f:.4f}")
    print(f"  Mother: {avg_sim_m:.4f} ± {std_sim_m:.4f}")
    print(f"  Average: {avg_sim_total:.4f}")
    
    if scores["lpips"]:
        avg_lpips = np.mean(scores["lpips"])
        std_lpips = np.std(scores["lpips"])
        print(f"\n[LPIPS Score] (Lower is better)")
        print(f"  Average: {avg_lpips:.4f} ± {std_lpips:.4f}")
        print(f"  (측정 샘플 수: {len(scores['lpips'])}/{num_samples})")
    else:
        print(f"\n[LPIPS Score]: N/A (Ground Truth 자녀 이미지가 없습니다)")
    
    # KinStyle 방식: GT Similarity (생성 자녀 vs 실제 자녀)
    if scores["sim_gt"]:
        avg_sim_gt = np.mean(scores["sim_gt"])
        std_sim_gt = np.std(scores["sim_gt"])
        print(f"\n[GT Similarity] (KinStyle 방식 - 생성 자녀 vs 실제 자녀)")
        print(f"  Average: {avg_sim_gt:.4f} ± {std_sim_gt:.4f}")
        print(f"  (측정 샘플 수: {len(scores['sim_gt'])}/{num_samples})")
        print(f"  💡 해석: 생성된 자녀가 실제 자녀와 얼마나 유사한지 측정")
    else:
        print(f"\n[GT Similarity]: N/A (Ground Truth 자녀 이미지가 없습니다)")
    
    print(f"\n[Generated Images]")
    print(f"  저장 위치: {args.out_dir}")
    print(f"  총 {num_samples}개 이미지 생성됨")
    
    print(f"\n[FID 계산 방법]")
    print(f"  실제 자녀 이미지 폴더와 생성된 이미지 폴더의 FID를 계산하려면:")
    print(f"  pip install pytorch-fid")
    print(f"  python -m pytorch_fid <실제_자녀_폴더> {args.out_dir}")
    
    print("="*60)
    
    # 결과를 파일로 저장
    result_file = os.path.join(args.out_dir, "evaluation_results.txt")
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write("GeneX v2.0 Evaluation Results (CSV Mode)\n")
        f.write("="*60 + "\n")
        f.write(f"Evaluated Pairs: {num_samples}\n")
        f.write(f"\nKinship Similarity (Father): {avg_sim_f:.4f} ± {std_sim_f:.4f}\n")
        f.write(f"Kinship Similarity (Mother): {avg_sim_m:.4f} ± {std_sim_m:.4f}\n")
        f.write(f"Kinship Similarity (Average): {avg_sim_total:.4f}\n")
        if scores["lpips"]:
            f.write(f"\nLPIPS Score: {avg_lpips:.4f} ± {std_lpips:.4f}\n")
        if scores["sim_gt"]:
            avg_sim_gt = np.mean(scores["sim_gt"])
            std_sim_gt = np.std(scores["sim_gt"])
            f.write(f"\nGT Similarity (KinStyle 방식): {avg_sim_gt:.4f} ± {std_sim_gt:.4f}\n")
            f.write(f"  - 생성 자녀 vs 실제 자녀 간의 코사인 유사도\n")
        f.write(f"\nGenerated images: {args.out_dir}\n")
    print(f"\n✅ 결과가 저장되었습니다: {result_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GeneX v2.0 평가 스크립트 (CSV 지원 버전)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  # 기본 사용 (validation_aligned_map.csv)
  python evaluate_v2.py \\
      --checkpoint ./checkpoints_v3_final/split_fusion_best.pt \\
      --csv_path ./data/validation_aligned_map.csv \\
      --out_dir ./output/eval_results

  # 샘플 수 제한 (테스트용)
  python evaluate_v2.py \\
      --checkpoint ./checkpoints_v3_final/split_fusion_best.pt \\
      --csv_path ./data/validation_aligned_map.csv \\
      --out_dir ./output/eval_results \\
      --limit 100

  # 다른 데이터 루트 지정
  python evaluate_v2.py \\
      --checkpoint ./checkpoints_v3_final/split_fusion_best.pt \\
      --csv_path ./data/validation_aligned_map.csv \\
      --data_root /path/to/data \\
      --out_dir ./output/eval_results

  # 나이 조절 적용 (더 성인스럽게)
  python evaluate_v2.py \\
      --checkpoint ./checkpoints_v3_final/split_fusion_best.pt \\
      --csv_path ./data/validation_aligned_map.csv \\
      --out_dir ./output/eval_results \\
      --age_factor 0.6
        """
    )
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="학습된 SplitFusion 체크포인트 경로 (.pt)")
    parser.add_argument("--csv_path", type=str, default="./data/validation_aligned_map.csv",
                        help="CSV 매핑 파일 경로 (기본: ./data/validation_aligned_map.csv)")
    parser.add_argument("--data_root", type=str, default=".",
                        help="CSV 내 이미지 경로의 루트 디렉토리 (기본: 현재 디렉토리)")
    parser.add_argument("--out_dir", type=str, default="./output/evaluation_results",
                        help="생성된 자녀 이미지 저장 폴더")
    parser.add_argument("--limit", type=int, default=0,
                        help="테스트할 샘플 수 제한 (0=전체, 기본: 0)")
    parser.add_argument("--age_factor", type=float, default=0.0,
                        help="나이 조절 강도 (0.0=아기 그대로, 1.0=부모 얼굴형 그대로, 기본: 0.0)")
    
    args = parser.parse_args()
    evaluate(args)
