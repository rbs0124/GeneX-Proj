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
import random

# AUC 계산용
try:
    from sklearn.metrics import roc_auc_score
except ImportError:
    print("⚠️  경고: sklearn이 설치되지 않아 AUC 계산을 건너뜁니다.")
    print("   설치 명령어: pip install scikit-learn")
    roc_auc_score = None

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
from age_gender_utils import (
    get_s_space_direction,
    apply_age_direction,
    apply_known_gender,
    layers_up_to_resolution,
    AgeCalibration,
    DirectionPaths,
)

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

    # 1.5 나이 조정 / 성별 조건화용 방향벡터 로드 (선택적, 기본 동작에는 영향 없음)
    age_direction_s = None
    age_calibration = None
    gender_direction_s = None
    if args.age_diff_years != 0.0:
        print(f"  - [나이 조정] 방향벡터 로드 중... (age_diff_years={args.age_diff_years})")
        age_direction_s = get_s_space_direction(
            G, args.age_direction_path, device, cache_path=DirectionPaths.AGE_S_CACHE
        )
        age_calibration = AgeCalibration.load(args.age_calibration)
        print(f"    캘리브레이션: {age_calibration.num_samples}개 샘플로 피팅됨 "
              f"(slope={age_calibration.slope:.4f}, intercept={age_calibration.intercept:.4f})")
    gender_layer_range = None
    if args.gender != "none":
        print(f"  - [성별 조건화] 방향벡터 로드 중... (gender={args.gender})")
        gender_direction_s = get_s_space_direction(
            G, args.gender_direction_path, device, cache_path=DirectionPaths.GENDER_S_CACHE
        )
        gender_layer_end = layers_up_to_resolution(G, args.gender_max_resolution)
        gender_layer_range = (0, gender_layer_end)
        print(f"    적용 레이어 범위: (0, {gender_layer_end}) "
              f"(해상도 <= {args.gender_max_resolution}px, strength={args.gender_strength})")

    # 2. CSV 데이터 로드
    print("[3/3] 테스트 데이터셋 로딩 중...")
    if not os.path.exists(args.csv_path):
        print(f"❌ 오류: CSV 파일을 찾을 수 없습니다: {args.csv_path}")
        return
    
    df = pd.read_csv(args.csv_path)
    total_samples = len(df)
    
    # 테스트용으로 일부만 사용할 경우 (옵션)
    if args.limit > 0:
        df = df.head(args.limit)
        print(f"  - [INFO] 테스트 샘플 수 제한: {args.limit}개 (전체: {total_samples}개)")
    else:
        print(f"  - [INFO] 전체 샘플 사용: {total_samples}개")
    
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
        "kin_neg": [],  # Negative 점수 추가 (가짜 가족)
        "lpips": [],
        "sim_gt": []  # KinStyle 방식: 생성 자녀 vs 실제 자녀 (GT Similarity)
    }
    
    # AUC 계산용 리스트 (Positive: 1, Negative: 0)
    y_true = []  # 정답 레이블 (1=진짜 가족, 0=가짜 가족)
    y_scores = []  # 코사인 유사도 점수
    
    # 메타데이터 저장용 (부모 정보 추적)
    metadata_list = []
    
    # [수정됨] 가족 단위로 부모 경로 수집 (가족 ID: 폴더명 기준)
    # { "family_id": {"f": [path1, ...], "m": [path2, ...]} }
    family_pool = {}
    
    print("  - Negative Pair 생성을 위한 데이터셋 인덱싱 중...")
    for _, row in df.iterrows():
        f_path = row['father_path']
        m_path = row['mother_path']
        
        # 경로 정규화
        if f_path.startswith('./'):
            f_path = f_path[2:]
        if m_path.startswith('./'):
            m_path = m_path[2:]
        f_path = os.path.join(args.data_root, f_path) if args.data_root != "." else f_path
        m_path = os.path.join(args.data_root, m_path) if args.data_root != "." else m_path
        f_path = f_path.replace('\\', '/')
        m_path = m_path.replace('\\', '/')
        
        if not (os.path.exists(f_path) and os.path.exists(m_path)):
            continue

        # 가족 ID 추출 (CSV에 family_id가 있으면 사용, 없으면 폴더명 추론)
        if 'family_id' in row:
            fid = str(row['family_id'])
        else:
            # 예: data/t6/t6f.png -> t6
            fid = os.path.basename(os.path.dirname(f_path))
            
        if fid not in family_pool:
            family_pool[fid] = {"f": [], "m": []}
        
        # 중복 방지하며 추가
        if f_path not in family_pool[fid]["f"]:
            family_pool[fid]["f"].append(f_path)
        if m_path not in family_pool[fid]["m"]:
            family_pool[fid]["m"].append(m_path)
            
    all_family_ids = list(family_pool.keys())
    print(f"  - [INFO] 총 {len(all_family_ids)}개의 고유 가족 그룹 식별됨")
    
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
            
            # 현재 샘플의 가족 ID
            if 'family_id' in row:
                current_fid = str(row['family_id'])
            else:
                # 폴더명에서 추론
                current_fid = os.path.basename(os.path.dirname(f_path))
            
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

            # --- 나이 조정 (실종 당시 나이 vs 현재 추정 나이의 차이를 반영) ---
            if age_direction_s is not None:
                scalar = age_calibration.years_to_scalar(args.age_diff_years)
                s_child_list = apply_age_direction(s_child_list, age_direction_s, scalar)

            # --- 성별 조건화 (신고서상 이미 알려진 성별을 반영해 보정) ---
            if gender_direction_s is not None:
                s_child_list = apply_known_gender(
                    s_child_list, gender_direction_s, args.gender,
                    strength=args.gender_strength, layer_range=gender_layer_range
                )

            s_child_grouped = group_s_code_by_blocks(G, s_child_list)
            img_c_gen = G.synthesis(ws=None, styles=s_child_grouped, noise_mode='const')

            # 결과 저장 (파일명에 부모 정보 포함)
            family_id = row.get('family_id', idx)

            # 부모 파일명에서 확장자 제거하고 안전하게 만들기
            def sanitize_filename(name):
                """파일명에서 특수문자 제거 및 길이 제한"""
                # 특수문자 제거 (알파벳, 숫자, 언더스코어, 하이픈만 허용)
                import re
                name = re.sub(r'[^a-zA-Z0-9_-]', '_', name)
                # 길이 제한 (Windows 파일명 길이 제한 고려)
                max_len = 15
                if len(name) > max_len:
                    name = name[:max_len]
                return name

            father_basename = sanitize_filename(os.path.splitext(os.path.basename(f_path))[0])
            mother_basename = sanitize_filename(os.path.splitext(os.path.basename(m_path))[0])

            # 파일명 형식: {family_id}_{idx}_f{father}_m{mother}.png
            save_name = f"{family_id}_{idx}_f{father_basename}_m{mother_basename}.png"
            save_path = os.path.join(args.out_dir, save_name)
            tensor2im(img_c_gen[0]).save(save_path)

            # 메타데이터 저장
            metadata_list.append({
                "generated_image": save_name,
                "family_id": family_id,
                "father_path": row['father_path'],
                "mother_path": row['mother_path'],
                "child_path": row.get('child_path', ''),
                "father_similarity": None,  # 나중에 채워짐
                "mother_similarity": None,  # 나중에 채워짐
            })

            # --- Metrics ---
            # Kinship (Cosine Sim)
            # FaceNet 입력은 (0, 1) 범위, 160x160 크기
            face_f = F.interpolate((img_f + 1) / 2, (160, 160), mode='bilinear', align_corners=False)
            face_m = F.interpolate((img_m + 1) / 2, (160, 160), mode='bilinear', align_corners=False)
            face_c = F.interpolate((img_c_gen + 1) / 2, (160, 160), mode='bilinear', align_corners=False)
            
            emb_f = facenet(face_f)
            emb_m = facenet(face_m)
            emb_c = facenet(face_c)
            
            # Positive pairs (진짜 가족)
            score_f = F.cosine_similarity(emb_c, emb_f).item()
            score_m = F.cosine_similarity(emb_c, emb_m).item()
            
            scores["kin_f"].append(score_f)
            scores["kin_m"].append(score_m)
            
            # 메타데이터에 유사도 점수 추가
            if metadata_list:
                metadata_list[-1]["father_similarity"] = score_f
                metadata_list[-1]["mother_similarity"] = score_m
            
            # AUC 계산용: Positive pairs 추가
            y_true.append(1)  # 진짜 아버지
            y_scores.append(score_f)
            y_true.append(1)  # 진짜 어머니
            y_scores.append(score_m)
            
            # Negative pairs (가짜 가족) - 가족 ID 기준으로 엄격하게 필터링
            # 현재 가족 ID가 아닌 다른 가족 ID 리스트 생성
            other_fids = [fid for fid in all_family_ids if fid != current_fid]
            
            if len(other_fids) > 0:
                # 랜덤하게 다른 가족 하나 선택
                random_fid = random.choice(other_fids)
                
                # 그 가족의 아빠/엄마 중 랜덤 선택
                if len(family_pool[random_fid]["f"]) > 0 and len(family_pool[random_fid]["m"]) > 0:
                    wrong_f_path = random.choice(family_pool[random_fid]["f"])
                    wrong_m_path = random.choice(family_pool[random_fid]["m"])
                    
                    try:
                        # 다른 가족의 부모 이미지 로드
                        img_wrong_f = transform(Image.open(wrong_f_path).convert("RGB")).unsqueeze(0).to(device)
                        img_wrong_m = transform(Image.open(wrong_m_path).convert("RGB")).unsqueeze(0).to(device)
                        
                        # FaceNet 임베딩 추출
                        face_wrong_f = F.interpolate((img_wrong_f + 1) / 2, (160, 160), mode='bilinear', align_corners=False)
                        face_wrong_m = F.interpolate((img_wrong_m + 1) / 2, (160, 160), mode='bilinear', align_corners=False)
                        
                        emb_wrong_f = facenet(face_wrong_f)
                        emb_wrong_m = facenet(face_wrong_m)
                        
                        # Negative pairs 점수 계산
                        score_neg_f = F.cosine_similarity(emb_c, emb_wrong_f).item()
                        score_neg_m = F.cosine_similarity(emb_c, emb_wrong_m).item()
                        
                        # Negative 점수 저장
                        scores["kin_neg"].append(score_neg_f)
                        scores["kin_neg"].append(score_neg_m)
                        
                        # AUC 계산용: Negative pairs 추가
                        y_true.append(0)  # 가짜 아버지
                        y_scores.append(score_neg_f)
                        y_true.append(0)  # 가짜 어머니
                        y_scores.append(score_neg_m)
                    except Exception as e:
                        # 다른 부모 이미지 로드 실패 시 스킵
                        pass
            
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
    
    # Negative 점수 계산
    avg_neg = np.mean(scores["kin_neg"]) if scores["kin_neg"] else 0.0
    std_neg = np.std(scores["kin_neg"]) if scores["kin_neg"] else 0.0
    
    print("\n" + "="*60)
    print("  Evaluation Results (GeneX v2.0 - Fixed AUC)")
    print("="*60)
    print(f"Evaluated Pairs: {num_samples}")
    print(f"\n[Kinship Similarity]")
    print(f"  Father: {avg_sim_f:.4f} ± {std_sim_f:.4f}")
    print(f"  Mother: {avg_sim_m:.4f} ± {std_sim_m:.4f}")
    print(f"  Average (Positive): {avg_sim_total:.4f}")
    
    if scores["kin_neg"]:
        print(f"\n[Negative Pairs] (가짜 가족)")
        print(f"  Average: {avg_neg:.4f} ± {std_neg:.4f}  <-- 낮아야 정상 (0.0 근처)")
        print(f"  Gap (Pos - Neg): {avg_sim_total - avg_neg:.4f}  <-- 클수록 좋음")
    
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
    
    # AUC (Area Under Curve) 계산
    if roc_auc_score is not None and len(y_true) > 0 and len(set(y_true)) > 1:
        try:
            auc_score = roc_auc_score(y_true, y_scores)
            print(f"\n" + "="*60)
            print(f"🔥 [AUC Score] (Area Under ROC Curve)")
            print("="*60)
            print(f"  AUC: {auc_score:.4f}")
            print(f"  (Positive pairs: {y_true.count(1)}개, Negative pairs: {y_true.count(0)}개)")
            print(f"\n💡 해석:")
            if auc_score > 0.9:
                print(f"   ✅ 매우 우수: 진짜 가족과 가짜 가족을 거의 완벽하게 구분")
            elif auc_score > 0.8:
                print(f"   ✅ 우수: 진짜 가족과 가짜 가족을 잘 구분")
            elif auc_score > 0.7:
                print(f"   ⚠️  보통: 어느 정도 구분 가능")
            elif auc_score > 0.6:
                print(f"   ⚠️  낮음: 구분 능력이 부족")
            else:
                print(f"   ❌ 매우 낮음: 거의 구분하지 못함 (랜덤 수준)")
                if scores["kin_neg"]:
                    print(f"   💡 디버깅: Pos={avg_sim_total:.4f}, Neg={avg_neg:.4f}, Gap={avg_sim_total - avg_neg:.4f}")
                    if abs(avg_sim_total - avg_neg) < 0.1:
                        print(f"   ⚠️  Pos와 Neg 점수가 거의 같습니다. 모델이 '평균 얼굴'을 생성하고 있을 수 있습니다.")
            print(f"\n📊 AUC 설명:")
            print(f"   - 1.0: 완벽한 구분 (진짜 가족은 항상 높은 점수, 가짜 가족은 항상 낮은 점수)")
            print(f"   - 0.5: 랜덤 수준 (구분 불가)")
            print(f"   - 0.0: 완전히 반대로 구분 (이론적으로만 가능)")
        except Exception as e:
            print(f"\n⚠️  AUC 계산 실패: {e}")
    elif roc_auc_score is None:
        print(f"\n⚠️  AUC 계산 생략: sklearn이 설치되지 않았습니다")
    else:
        print(f"\n⚠️  AUC 계산 생략: 충분한 데이터가 없습니다")
    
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
        f.write(f"Kinship Similarity (Average - Positive): {avg_sim_total:.4f}\n")
        if scores["kin_neg"]:
            f.write(f"Kinship Similarity (Negative - Fake Family): {avg_neg:.4f} ± {std_neg:.4f}\n")
            f.write(f"Gap (Pos - Neg): {avg_sim_total - avg_neg:.4f}\n")
        if scores["lpips"]:
            f.write(f"\nLPIPS Score: {avg_lpips:.4f} ± {std_lpips:.4f}\n")
        if scores["sim_gt"]:
            avg_sim_gt = np.mean(scores["sim_gt"])
            std_sim_gt = np.std(scores["sim_gt"])
            f.write(f"\nGT Similarity (KinStyle 방식): {avg_sim_gt:.4f} ± {std_sim_gt:.4f}\n")
            f.write(f"  - 생성 자녀 vs 실제 자녀 간의 코사인 유사도\n")
        if roc_auc_score is not None and len(y_true) > 0 and len(set(y_true)) > 1:
            try:
                auc_score = roc_auc_score(y_true, y_scores)
                f.write(f"\nAUC Score (Area Under ROC Curve): {auc_score:.4f}\n")
                f.write(f"  - Positive pairs: {y_true.count(1)}개, Negative pairs: {y_true.count(0)}개\n")
                f.write(f"  - 진짜 가족과 가짜 가족을 구분하는 능력 측정\n")
                f.write(f"  - 가족 ID 기준으로 엄격하게 필터링된 Negative Pair 사용\n")
            except:
                pass
        f.write(f"\nGenerated images: {args.out_dir}\n")
    print(f"\n✅ 결과가 저장되었습니다: {result_file}")
    
    # 메타데이터 CSV 파일 저장
    if metadata_list:
        metadata_df = pd.DataFrame(metadata_list)
        metadata_csv = os.path.join(args.out_dir, "image_metadata.csv")
        metadata_df.to_csv(metadata_csv, index=False, encoding='utf-8')
        print(f"✅ 메타데이터 CSV 저장 완료: {metadata_csv}")
        print(f"   - 총 {len(metadata_df)}개 이미지의 부모 정보 포함")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GeneX v2.0 평가 스크립트 (CSV 지원 버전)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  # 기본 사용 (전체 352개 샘플 평가)
  python evaluate_v2.py \\
      --checkpoint ./checkpoints_v3_final/split_fusion_best.pt \\
      --csv_path ./data/validation_aligned_map_v2.csv \\
      --out_dir ./output/eval_results

  # 샘플 수 제한 (테스트용, 예: 100개만)
  python evaluate_v2.py \\
      --checkpoint ./checkpoints_v3_final/split_fusion_best.pt \\
      --csv_path ./data/validation_aligned_map_v2.csv \\
      --out_dir ./output/eval_results \\
      --limit 100

  # 다른 데이터 루트 지정
  python evaluate_v2.py \\
      --checkpoint ./checkpoints_v3_final/split_fusion_best.pt \\
      --csv_path ./data/validation_aligned_map_v2.csv \\
      --data_root /path/to/data \\
      --out_dir ./output/eval_results

  # 나이 조절 적용 (더 성인스럽게, 전체 352개 평가)
  python evaluate_v2.py \\
      --checkpoint ./checkpoints_v3_final/split_fusion_best.pt \\
      --csv_path ./data/validation_aligned_map_v2.csv \\
      --out_dir ./output/eval_results \\
      --age_factor 0.6

  # 장기 실종 아동 나이 조정 (실종 당시 5세, 현재 추정 12세) + 성별 보정(여아)
  # 사전에 calibrate_age_direction.py를 한 번 실행해 age_calibration.json이 있어야 함
  python evaluate_v2.py \\
      --checkpoint ./checkpoints_v3_final/split_fusion_best6.pt \\
      --csv_path ./data/validation_aligned_map_v2.csv \\
      --out_dir ./output/eval_results \\
      --age_diff_years 7.0 \\
      --gender female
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
                        help="테스트할 샘플 수 제한 (0=전체 사용, 기본: 0=전체 352개)")
    parser.add_argument("--age_factor", type=float, default=0.0,
                        help="나이 조절 강도 (0.0=아기 그대로, 1.0=부모 얼굴형 그대로, 기본: 0.0)")

    # --- 나이 조정 / 성별 조건화 (추론 후처리, 기본값은 기존 동작 유지) ---
    parser.add_argument("--age_diff_years", type=float, default=0.0,
                        help="'실종 당시 나이'와 '현재 추정 나이'의 차이(년). "
                             "0.0(기본)이면 나이 조정을 적용하지 않음. "
                             "예: 실종 당시 5세, 현재 추정 12세 -> 7.0")
    parser.add_argument("--age_direction_path", type=str, default=DirectionPaths.AGE_W,
                        help="W+ 나이 방향벡터 경로 (기본: e4e 공식 배포 age.pt)")
    parser.add_argument("--age_calibration", type=str, default=DirectionPaths.AGE_CALIBRATION,
                        help="calibrate_age_direction.py로 생성한 캘리브레이션 JSON 경로")
    parser.add_argument("--gender", type=str, default="none", choices=["none", "male", "female"],
                        help="이미 알려진 성별(신고서상 성별 등)을 반영해 보정. "
                             "'none'(기본)이면 성별 조건화를 적용하지 않음")
    parser.add_argument("--gender_direction_path", type=str, default=DirectionPaths.GENDER_W,
                        help="W+ 성별 방향벡터 경로 (기본: InterFaceGAN gender.npy)")
    parser.add_argument("--gender_strength", type=float, default=1.5,
                        help="성별 보정 강도 (기본: 1.5, novel/05_gender_control.md 권장값)")
    parser.add_argument("--gender_max_resolution", type=int, default=64,
                        help="성별 보정을 적용할 최대 해상도 (기본: 64px, 즉 4~64px 해상도 블록에 적용). "
                             "너무 높이면(256+) 피부 질감/색감까지 바뀔 수 있음")

    args = parser.parse_args()
    evaluate(args)
