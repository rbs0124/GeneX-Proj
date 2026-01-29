"""
inference_v2.py
===============
GeneX v2.0 (실험 브랜치용) 추론 스크립트.

현재 구현 범위 (Phase 1 시작점):
- e4e로 부모 이미지를 W+(ws)로 인코딩
- StyleGAN2-ADA Generator의 affine(modulation) 출력으로부터 S-code를 추출 (W+ -> S)
- 3-Split Fusion MLP로 S_child(flat)를 예측

주의:
- StyleGAN2-ADA는 기본적으로 ws(W+)를 입력으로 synthesis를 수행합니다.
- S-code를 generator에 바로 주입하려면 generator의 forward를 크게 수정해야 합니다.
  따라서 이 스크립트는 현재 단계에서는 S-code를 파일로 저장(dump)하는 용도로 사용합니다.
"""

import os
import sys
import argparse
import bz2
import urllib.request

import torch
from torchvision import transforms
from PIL import Image
import dlib
import numpy as np

sys.path.append("stylegan2")

from e4e.models.psp import pSp
from stylegan2 import legacy
from stylegan2.training.networks import Generator  # 우리가 수정한 로컬 networks.py의 클래스

from s_space import extract_s_code_from_ws, unflatten_s_code
from my_models_v2 import SplitFusionBlock, SplitSpec


# === 얼굴 랜드마크 모델 다운로드 (없으면 자동 다운로드) ===
LANDMARKS_MODEL_URL = 'http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2'
LANDMARKS_MODEL_PATH = 'shape_predictor_68_face_landmarks.dat'

def _unpack_bz2(src_path):
    """BZ2 압축 해제"""
    dst_path = src_path[:-4]
    if os.path.exists(dst_path):
        return dst_path
    print(f'Decompressing {src_path}...')
    with bz2.BZ2File(src_path, 'rb') as f_in, open(dst_path, 'wb') as f_out:
        f_out.write(f_in.read())
    return dst_path

def _ensure_landmarks_model():
    """랜드마크 모델이 없으면 자동 다운로드"""
    if not os.path.exists(LANDMARKS_MODEL_PATH):
        print(f'Downloading {LANDMARKS_MODEL_URL}...')
        urllib.request.urlretrieve(LANDMARKS_MODEL_URL, LANDMARKS_MODEL_PATH + '.bz2')
        _unpack_bz2(LANDMARKS_MODEL_PATH + '.bz2')
    return LANDMARKS_MODEL_PATH

# 전역 predictor와 detector (한 번만 로드)
_predictor = None
_detector = None

def _get_predictor_and_detector():
    """Predictor와 Detector 초기화 (한 번만)"""
    global _predictor, _detector
    if _predictor is None or _detector is None:
        model_path = _ensure_landmarks_model()
        _detector = dlib.get_frontal_face_detector()
        _predictor = dlib.shape_predictor(model_path)
    return _predictor, _detector

# === 이미지 처리 ===
def get_landmark(filepath, predictor, detector):
    """이미지에서 얼굴 랜드마크 추출"""
    img = dlib.load_rgb_image(filepath)
    dets = detector(img, 1)
    
    if len(dets) == 0:
        return None  # 얼굴 못 찾음
    
    # 가장 큰 얼굴 선택
    shape = predictor(img, dets[0])
    t = list(shape.parts())
    a = []
    for tt in t:
        a.append([tt.x, tt.y])
    lm = np.array(a)
    return lm

def align_face(image_path, target_size=(256, 256)):
    """
    FFHQ 스타일로 얼굴 정렬 (align_images.py와 동일한 방식)
    
    Args:
        image_path: 입력 이미지 경로
        target_size: 최종 출력 크기 (기본: 256x256)
    
    Returns:
        PIL.Image: 정렬된 얼굴 이미지 (얼굴 못 찾으면 None)
    """
    predictor, detector = _get_predictor_and_detector()
    
    # 랜드마크 추출
    lm = get_landmark(image_path, predictor, detector)
    if lm is None:
        print(f"⚠️ 경고: '{image_path}'에서 얼굴을 찾지 못했습니다.")
        return None

    # FFHQ 표준 눈 위치 기준점
    lm_eye_left = lm[36:42]  # left-clockwise
    lm_eye_right = lm[42:48]  # right-clockwise
    lm_mouth_outer = lm[48:60]  # left-clockwise

    # 눈 중심 계산
    eye_left = np.mean(lm_eye_left, axis=0)
    eye_right = np.mean(lm_eye_right, axis=0)
    eye_avg = (eye_left + eye_right) * 0.5
    eye_to_eye = eye_right - eye_left
    mouth_left = lm_mouth_outer[0]
    mouth_right = lm_mouth_outer[6]
    mouth_avg = (mouth_left + mouth_right) * 0.5
    eye_to_mouth = mouth_avg - eye_avg

    # 기하학적 변환 (회전 및 스케일링)
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    
    # 이미지 변환 적용
    img = Image.open(image_path).convert('RGB')
    transform_size = 1024  # 고해상도 변환 후 리사이즈
    
    # QUAD 변환 (PIL.Image.QUAD 사용 - 더 정확한 변환)
    img = img.transform((transform_size, transform_size), Image.QUAD, (quad + 0.5).flatten(), Image.BILINEAR)
    if target_size[0] < transform_size:
        img = img.resize(target_size, Image.LANCZOS)

    return img


def group_s_code_by_blocks(G, s_code_per_layer):
    """
    per_layer S-code 리스트를 SynthesisNetwork가 기대하는 블록별 그룹으로 변환.
    
    extract_s_code_from_ws가 반환하는 per_layer는 이미 블록 순서대로 정렬되어 있으므로,
    그대로 사용하면 됩니다. (이 함수는 실제로는 pass-through)
    """
    # per_layer는 이미 올바른 순서로 되어 있음 (conv0, conv1, torgb 순서)
    return s_code_per_layer


class ConfigV2:
    E4E_CHECKPOINT_PATH = "./pretrained_models/e4e_ffhq_encode.pt"
    STYLEGAN2_CHECKPOINT_PATH = "./pretrained_models/ffhq.pkl"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    IMG_SIZE = 256


def load_models(cfg: ConfigV2):
    print("  - Loading e4e encoder...")
    ckpt = torch.load(cfg.E4E_CHECKPOINT_PATH, map_location="cpu")
    opts = ckpt["opts"]
    opts["checkpoint_path"] = cfg.E4E_CHECKPOINT_PATH
    opts = argparse.Namespace(**opts)
    e4e_encoder = pSp(opts).to(cfg.DEVICE).eval()

    print("  - Loading StyleGAN2 generator...")
    with open(cfg.STYLEGAN2_CHECKPOINT_PATH, "rb") as f:
        # 1. 일단 pickle에서 원본 모델을 로드 (가중치 추출용)
        # pickle 코드는 수정된 forward를 모르므로 'old_G'라고 부릅니다.
        old_G = legacy.load_network_pkl(f)["G_ema"].to(cfg.DEVICE)
    
    # 2. 우리가 수정한 networks.py의 Generator로 'new_G' 생성
    # FFHQ 설정에 맞는 파라미터로 초기화합니다.
    print("  - Constructing new Generator from local networks.py...")
    new_G = Generator(
        z_dim=old_G.z_dim,
        c_dim=old_G.c_dim,
        w_dim=old_G.w_dim,
        img_resolution=old_G.img_resolution,
        img_channels=old_G.img_channels,
        # FFHQ 기본 설정 (channel_base=32768, channel_max=512)은 networks.py 기본값과 일치
    ).to(cfg.DEVICE).eval()

    # 3. 가중치 이식 (State Dict Copy)
    # 껍데기는 우리가 만든 '수정된 코드', 내용은 '학습된 FFHQ 가중치'가 됩니다.
    new_G.load_state_dict(old_G.state_dict())
    
    print("  - [Success] Weights transferred to the modified Generator!")
    
    # old_G는 이제 필요 없으므로 삭제 (메모리 절약)
    del old_G
    
    return e4e_encoder, new_G


def load_image(path: str, cfg: ConfigV2, use_alignment=True):
    """
    이미지 로드 및 전처리 (자동 얼굴 정렬 옵션 포함)
    
    Args:
        path: 이미지 경로
        cfg: ConfigV2 설정 객체
        use_alignment: 자동 얼굴 정렬 사용 여부 (기본: True)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {path}")
    
    # 변환 설정 (align_face에서 이미 256x256으로 리사이즈하므로 Resize는 제거)
    tfm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    
    # 자동 얼굴 정렬 사용
    if use_alignment:
        try:
            img = align_face(path, target_size=(cfg.IMG_SIZE, cfg.IMG_SIZE))
            if img is None:
                # 얼굴을 찾지 못한 경우 원본 사용
                print(f"⚠️ 얼굴 정렬 실패 ({path}): 얼굴을 찾을 수 없습니다.")
                print("   원본 이미지를 사용합니다.")
                img = Image.open(path).convert("RGB")
                # 원본 이미지는 리사이즈 필요
                img = img.resize((cfg.IMG_SIZE, cfg.IMG_SIZE), Image.LANCZOS)
        except Exception as e:
            print(f"⚠️ 얼굴 정렬 실패 ({path}): {e}")
            print("   원본 이미지를 사용합니다.")
            img = Image.open(path).convert("RGB")
            # 원본 이미지는 리사이즈 필요
            img = img.resize((cfg.IMG_SIZE, cfg.IMG_SIZE), Image.LANCZOS)
    else:
        img = Image.open(path).convert("RGB")
        img = img.resize((cfg.IMG_SIZE, cfg.IMG_SIZE), Image.LANCZOS)
    
    x = tfm(img).unsqueeze(0).to(cfg.DEVICE)
    return x


def main():
    parser = argparse.ArgumentParser(
        description="GeneX v2.0 inference (W+ -> S -> SplitFusion)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  # 기본 사용 (아기 버전)
  python inference_v2.py \\
      --father_path ./data/father.jpg \\
      --mother_path ./data/mother.jpg \\
      --checkpoint ./checkpoints_v3_final/split_fusion_best.pt \\
      --out_image ./output/child.png

  # 나이 조절 적용 (더 성인스럽게, age_factor: 0.0~1.0)
  python inference_v2.py \\
      --father_path ./data/father.jpg \\
      --mother_path ./data/mother.jpg \\
      --checkpoint ./checkpoints_v3_final/split_fusion_best.pt \\
      --out_image ./output/child_adult.png \\
      --age_factor 0.6

  # 나이 조절 강도 설명:
  # - 0.0: 아기 그대로 (기본값)
  # - 0.3~0.5: 청소년 느낌
  # - 0.6~0.8: 성인 느낌 (권장)
  # - 1.0: 부모 얼굴형 그대로
        """
    )
    parser.add_argument("--father_path", type=str, required=True, help="아버지 이미지 경로")
    parser.add_argument("--mother_path", type=str, required=True, help="어머니 이미지 경로")
    parser.add_argument("--checkpoint", type=str, required=True, help="학습된 SplitFusionBlock 체크포인트 경로")
    parser.add_argument("--dump_dir", type=str, default=None, help="S-code dump output directory (선택)")
    parser.add_argument("--out_image", type=str, default=None, help="생성된 자녀 이미지 저장 경로 (선택)")
    parser.add_argument("--sanity_recon_dir", type=str, default=None, help="부모 S-code로 재합성한 이미지 저장 폴더 (선택)")
    parser.add_argument("--age_factor", type=float, default=0.0, 
                        help="나이 조절 강도 (0.0=아기 그대로, 0.6~0.8=성인 느낌 권장, 1.0=부모 얼굴형 그대로, 기본: 0.0)")
    args = parser.parse_args()

    cfg = ConfigV2()
    if args.dump_dir:
        os.makedirs(args.dump_dir, exist_ok=True)

    print("=" * 60)
    print("GeneX v2.0 Inference")
    print("=" * 60)

    # 모델 로드
    print("[1/4] 사전 학습된 모델 로딩 중...")
    e4e, G = load_models(cfg)
    print("[OK] e4e & StyleGAN2 로드 완료")

    # 체크포인트 로드
    print(f"[2/4] SplitFusionBlock 체크포인트 로딩 중: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    
    # 체크포인트에서 split과 s_dims 추출
    if "split" in ckpt:
        split_dict = ckpt["split"]
        split = SplitSpec(
            coarse_layers=tuple(split_dict["coarse_layers"]),
            medium_layers=tuple(split_dict["medium_layers"]),
            fine_layers=tuple(split_dict["fine_layers"]),
        )
    else:
        # 기본값 사용 (체크포인트에 없을 경우)
        split = SplitSpec()
        print("⚠️  체크포인트에 split 정보가 없어 기본값을 사용합니다.")
    
    s_dims = ckpt.get("s_dims", None)
    if s_dims is None:
        raise ValueError("체크포인트에 s_dims가 없습니다. 체크포인트 파일을 확인해주세요.")
    
    # 모델 생성 및 가중치 로드
    fusion = SplitFusionBlock(s_dims=s_dims, split=split).to(cfg.DEVICE).eval()
    fusion.load_state_dict(ckpt["model_state_dict"])
    epoch = ckpt.get("epoch", "N/A")
    print(f"[OK] SplitFusionBlock 로드 완료 (Epoch: {epoch})")
    print(f"  - s_dims: {len(s_dims)} layers, total_dim: {sum(s_dims)}")
    print(f"  - split: coarse={split.coarse_layers}, medium={split.medium_layers}, fine={split.fine_layers}")

    # 이미지 로드 및 인코딩 (자동 얼굴 정렬 적용)
    print(f"[3/4] 부모 이미지 자동 정렬 및 인코딩 중...")
    father = load_image(args.father_path, cfg, use_alignment=True)
    mother = load_image(args.mother_path, cfg, use_alignment=True)
    print(f"[OK] 아버지: {args.father_path} (자동 정렬 완료)")
    print(f"[OK] 어머니: {args.mother_path} (자동 정렬 완료)")

    with torch.no_grad():
        _, w_f = e4e(father, randomize_noise=False, return_latents=True)  # [1, num_ws, 512]
        _, w_m = e4e(mother, randomize_noise=False, return_latents=True)

        s_f = extract_s_code_from_ws(G, w_f)
        s_m = extract_s_code_from_ws(G, w_m)
    print("[OK] W+ -> S 변환 완료")

    # 자녀 S-code 예측
    print(f"[4/4] 자녀 S-code 예측 중...")
    with torch.no_grad():
        s_child_flat = fusion(s_f.flat, s_m.flat)  # [1, D]
    print("[OK] 자녀 S-code 예측 완료")

    # --- (NEW) Sanity Check: 부모 S-code 주입으로 재합성 ---
    # 성공하면, "S 추출 -> S 주입"이 일관되게 동작하는지 확인 가능
    if args.sanity_recon_dir is not None:
        os.makedirs(args.sanity_recon_dir, exist_ok=True)
        with torch.no_grad():
            # per_layer를 블록별로 그룹화
            s_f_grouped = group_s_code_by_blocks(G, s_f.per_layer)
            s_m_grouped = group_s_code_by_blocks(G, s_m.per_layer)
            # 디버깅: None 체크
            print(f"[DEBUG] s_f.per_layer length: {len(s_f.per_layer)}")
            print(f"[DEBUG] s_f.per_layer types: {[type(s).__name__ for s in s_f.per_layer[:3]]}")
            print(f"[DEBUG] s_f.per_layer shapes: {[s.shape if s is not None else None for s in s_f.per_layer[:3]]}")
            s_f_grouped = group_s_code_by_blocks(G, s_f.per_layer)
            print(f"[DEBUG] s_f_grouped length: {len(s_f_grouped)}")
            print(f"[DEBUG] s_f_grouped is None: {s_f_grouped is None}")
            if s_f_grouped is not None:
                print(f"[DEBUG] s_f_grouped types: {[type(s).__name__ for s in s_f_grouped[:3]]}")
                print(f"[DEBUG] s_f_grouped shapes: {[s.shape if s is not None else None for s in s_f_grouped[:3]]}")
                for i, s in enumerate(s_f_grouped):
                    if s is None:
                        print(f"⚠️  Warning: s_f_grouped[{i}] is None")
            print(f"[DEBUG] G type: {type(G).__name__}")
            print(f"[DEBUG] G.synthesis type: {type(G.synthesis).__name__}")
            print(f"[DEBUG] G.synthesis.__class__.__name__: {G.synthesis.__class__.__name__}")
            print(f"[DEBUG] G.synthesis.__class__.__module__: {G.synthesis.__class__.__module__}")
            print(f"[DEBUG] hasattr(G.synthesis, 'forward'): {hasattr(G.synthesis, 'forward')}")
            if hasattr(G.synthesis, 'forward'):
                print(f"[DEBUG] G.synthesis.forward: {G.synthesis.forward}")
            print(f"[DEBUG] Calling G.synthesis(ws=None, styles=s_f_grouped)")
            print(f"[DEBUG] s_f_grouped type: {type(s_f_grouped)}, length: {len(s_f_grouped) if isinstance(s_f_grouped, (list, tuple)) else 'N/A'}")
            print(f"[DEBUG] Trying direct forward call...")
            try:
                # 직접 forward 호출 테스트
                father_recon = G.synthesis.forward(ws=None, styles=s_f_grouped)
            except Exception as e:
                print(f"[DEBUG] Exception type: {type(e).__name__}")
                print(f"[DEBUG] Exception message: {str(e)}")
                import traceback
                traceback.print_exc()
                raise
            mother_recon = G.synthesis(ws=None, styles=s_m_grouped)
            # [-1,1] -> [0,1]
            father_recon = (father_recon.clamp(-1, 1) + 1) / 2
            mother_recon = (mother_recon.clamp(-1, 1) + 1) / 2
            from torchvision.utils import save_image
            save_image(father_recon, os.path.join(args.sanity_recon_dir, "father_recon.png"))
            save_image(mother_recon, os.path.join(args.sanity_recon_dir, "mother_recon.png"))

    # --- (NEW) S_child 주입으로 자녀 이미지 생성 (나이 조절 옵션 포함) ---
    child_img = None
    if args.out_image is not None:
        s_child_list = unflatten_s_code(s_child_flat, s_f.dims)
        
        # 나이 조절: Coarse Layer (0~6번)를 부모 얼굴형과 섞기
        if args.age_factor > 0.0:
            print(f"[INFO] 나이 조절 적용 중... (age_factor: {args.age_factor:.2f})")
            s_f_list = unflatten_s_code(s_f.flat, s_f.dims)
            s_m_list = unflatten_s_code(s_m.flat, s_m.dims)
            
            # Coarse Layer (0~6번) 교체
            # 나이 조절 강도 (0.0 = 아기 그대로, 1.0 = 부모 얼굴형 그대로)
            age_factor = args.age_factor
            
            for i in range(min(7, len(s_child_list))):  # 최대 7개 레이어 (Coarse)
                # 아빠와 엄마의 얼굴형 평균
                parent_structure = (s_f_list[i] + s_m_list[i]) / 2
                # 아기 얼굴형에 부모 얼굴형 섞기
                s_child_list[i] = s_child_list[i] * (1 - age_factor) + parent_structure * age_factor
            
            print(f"[OK] Coarse Layer (0~{min(6, len(s_child_list)-1)}번)에 부모 얼굴형 적용 완료")
        
        # per_layer를 블록별로 그룹화
        s_child_grouped = group_s_code_by_blocks(G, s_child_list)
        with torch.no_grad():
            child_img = G.synthesis(ws=None, styles=s_child_grouped, noise_mode='random')
            child_img = (child_img.clamp(-1, 1) + 1) / 2
            from torchvision.utils import save_image
            os.makedirs(os.path.dirname(args.out_image), exist_ok=True)
            save_image(child_img, args.out_image)

    # dump (선택적)
    if args.dump_dir:
        torch.save(
            {
                "father_path": args.father_path,
                "mother_path": args.mother_path,
                "s_names": s_f.names,
                "s_dims": s_f.dims,
                "s_father_flat": s_f.flat.detach().cpu(),
                "s_mother_flat": s_m.flat.detach().cpu(),
                "s_child_pred_flat": s_child_flat.detach().cpu(),
            },
            os.path.join(args.dump_dir, "s_dump.pt"),
        )
        print(f"[OK] S-code dump 저장: {os.path.join(args.dump_dir, 's_dump.pt')}")

    print("=" * 60)
    print("[완료] GeneX v2.0 추론 완료!")
    print(f"- num_s_layers: {len(s_f.dims)}")
    print(f"- s_flat_dim: {s_f.flat.shape[1]}")
    if args.sanity_recon_dir is not None:
        print(f"- sanity recon dir: {args.sanity_recon_dir}")
    if args.out_image is not None:
        print(f"- child image: {args.out_image}")
    print("=" * 60)


if __name__ == "__main__":
    main()


