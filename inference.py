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
import dlib
import numpy as np
import scipy.ndimage
import bz2
import urllib.request
# cv2 대신 PIL만 사용 (DLL 오류 방지)
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("⚠️ OpenCV를 사용할 수 없습니다. PIL로 대체합니다.")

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
    GENDER_BOUNDARY_PATH = './pretrained_models/gender.npy'  # StyleGAN2 gender direction vector (18, 512)
    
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


def preprocess_image(image_path, transform, device, use_alignment=True):
    """
    이미지 로드 및 전처리 (자동 얼굴 정렬 옵션 포함)
    
    Args:
        image_path: 이미지 경로
        transform: torchvision transform
        device: 디바이스
        use_alignment: 자동 얼굴 정렬 사용 여부 (기본: True)
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {image_path}")
    
    # 자동 얼굴 정렬 사용
    if use_alignment:
        try:
            img = align_face(image_path, target_size=(256, 256))
            if img is None:
                # 얼굴을 찾지 못한 경우 원본 사용
                print(f"⚠️ 얼굴 정렬 실패 ({image_path}): 얼굴을 찾을 수 없습니다.")
                print("   원본 이미지를 사용합니다.")
                img = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"⚠️ 얼굴 정렬 실패 ({image_path}): {e}")
            print("   원본 이미지를 사용합니다.")
            img = Image.open(image_path).convert("RGB")
    else:
        img = Image.open(image_path).convert("RGB")
    
    return transform(img).unsqueeze(0).to(device)


def tensor_to_image(tensor):
    """[-1, 1] 범위의 텐서를 [0, 1] 범위로 변환"""
    return (tensor.clamp(-1, 1) + 1) / 2


# === 성별 방향 벡터 로드 ===
def load_gender_direction(boundary_path, device):
    """
    InterfaceGAN 성별 방향 벡터 로드
    
    Args:
        boundary_path: .npy 파일 경로
        device: 디바이스
    
    Returns:
        torch.Tensor: 성별 방향 벡터 [18, 512] 또는 None (파일 없으면)
    """
    if not os.path.exists(boundary_path):
        print(f"⚠️ 경고: 성별 방향 벡터 파일을 찾을 수 없습니다: {boundary_path}")
        print("   성별 제어 기능을 사용할 수 없습니다.")
        return None
    
    try:
        gender_direction = np.load(boundary_path)
        gender_direction = torch.from_numpy(gender_direction).float().to(device)
        
        # 형식 맞추기: [18, 512]로 정규화
        original_shape = gender_direction.shape
        original_ndim = gender_direction.ndim
        
        # 3D: [1, 18, 512] 또는 [batch, 18, 512] -> [18, 512]
        if gender_direction.ndim == 3:
            gender_direction = gender_direction[0] if gender_direction.shape[0] > 1 else gender_direction.squeeze(0)
        
        # 2D 처리
        elif gender_direction.ndim == 2:
            if gender_direction.shape == (18, 512):
                # 이미 올바른 형식
                pass
            elif gender_direction.shape == (1, 512):
                # [1, 512] - W 공간, W+로 변환
                gender_direction = gender_direction.squeeze(0)  # [512]
                gender_direction = gender_direction.unsqueeze(0).repeat(18, 1)  # [18, 512]
            elif gender_direction.shape[1] == 512:
                # [batch, 512] - W 공간, 첫 번째만 사용하고 W+로 변환
                gender_direction = gender_direction[0]  # [512]
                gender_direction = gender_direction.unsqueeze(0).repeat(18, 1)  # [18, 512]
            elif gender_direction.shape[0] == 512:
                # [512, ?] - W 공간 (transpose된 경우)
                gender_direction = gender_direction[:, 0] if gender_direction.shape[1] == 1 else gender_direction[0]  # [512]
                gender_direction = gender_direction.unsqueeze(0).repeat(18, 1)  # [18, 512]
            else:
                raise ValueError(f"예상치 못한 2D 형식: {original_shape}")
        
        # 1D 처리
        elif gender_direction.ndim == 1:
            if gender_direction.shape[0] == 9216:  # 18 * 512 (flattened)
                gender_direction = gender_direction.view(18, 512)
            elif gender_direction.shape[0] == 512:
                # [512] - W 공간, W+로 변환
                gender_direction = gender_direction.unsqueeze(0).repeat(18, 1)  # [18, 512]
            else:
                raise ValueError(f"예상치 못한 1D 형식: {original_shape}")
        
        # 최종 형식 확인
        if gender_direction.shape != (18, 512):
            raise ValueError(f"최종 변환 실패: {original_shape} -> {gender_direction.shape}, 예상: (18, 512)")
        
        # 방향 벡터 통계 출력 (디버깅)
        direction_norm = torch.norm(gender_direction).item()
        direction_mean = torch.mean(gender_direction).item()
        direction_std = torch.std(gender_direction).item()
        print(f"[OK] 성별 방향 벡터 로드 완료: {gender_direction.shape}")
        print(f"    통계: norm={direction_norm:.4f}, mean={direction_mean:.4f}, std={direction_std:.4f}")
        
        # 방향 벡터가 너무 작으면 정규화하고 스케일링
        if direction_norm < 5.0:
            print(f"    ⚠️ 방향 벡터가 작습니다. 정규화 후 스케일링합니다.")
            # 정규화
            gender_direction_normalized = gender_direction / (direction_norm + 1e-8)
            # 스케일링 (목표 norm: 10.0)
            target_norm = 10.0
            gender_direction = gender_direction_normalized * target_norm
            new_norm = torch.norm(gender_direction).item()
            print(f"    스케일링 후 norm: {new_norm:.4f}")
        
        return gender_direction
    
    except Exception as e:
        print(f"❌ 오류: 성별 방향 벡터 로드 실패: {e}")
        return None


def apply_gender_direction(w_latent, gender_direction, gender, strength=0.5, reverse=False, layer_range=None):
    """
    W+ latent에 성별 방향 벡터 적용
    
    Args:
        w_latent: W+ latent [batch, 18, 512]
        gender_direction: 성별 방향 벡터 [18, 512]
        gender: 'male', 'female', 또는 'neutral'
        strength: 방향 벡터 강도 (0.0~10.0, 기본: 0.5)
        reverse: 방향 벡터의 부호를 반대로 적용할지 여부
        layer_range: 적용할 레이어 범위 (None이면 모든 레이어, (start, end) 튜플)
    
    Returns:
        torch.Tensor: 수정된 W+ latent [batch, 18, 512]
    """
    if gender_direction is None:
        return w_latent
    
    if gender == 'neutral':
        return w_latent
    
    # 방향 벡터를 배치 차원에 맞춤
    # gender_direction: [18, 512] -> [1, 18, 512]
    direction = gender_direction.unsqueeze(0).clone()  # [1, 18, 512]
    
    # 부호 반전 옵션
    if reverse:
        direction = -direction
    
    # 방향 벡터의 크기 확인 및 추가 스케일링
    direction_norm = torch.norm(direction).item()
    if direction_norm < 1.0:
        # 방향 벡터가 너무 작으면 추가 스케일링
        scale_factor = 10.0 / (direction_norm + 1e-8)
        direction = direction * scale_factor
        print(f"    방향 벡터 추가 스케일링: {scale_factor:.2f}배")
    
    # 레이어 범위 설정 (StyleGAN에서 성별은 주로 저해상도 레이어에서 제어됨)
    if layer_range is None:
        # 기본값: 저해상도 레이어 0-5에만 적용 (더 부드러운 효과)
        layer_range = (0, 6)
    
    start_layer, end_layer = layer_range
    # 적용하지 않을 레이어는 0으로 설정
    if end_layer < 18:
        direction[:, end_layer:, :] = 0
    if start_layer > 0:
        direction[:, :start_layer, :] = 0
    
    # 방향 벡터의 크기 확인 및 스케일링
    # InterfaceGAN 방향 벡터는 보통 작은 값이므로, 더 큰 스케일로 적용
    direction_norm = torch.norm(direction).item()
    print(f"    방향 벡터 norm (적용 전): {direction_norm:.4f}")
    
    # 원본 latent와의 차이 계산 (디버깅)
    original_norm = torch.norm(w_latent).item()
    
    # 레이어별 가중치 적용 (저해상도 레이어에 더 강하게, 하지만 더 부드럽게)
    if layer_range[1] <= 18:
        # 레이어별 가중치: 저해상도 레이어(0-5)에 더 큰 가중치, 하지만 덜 강하게
        layer_weights = torch.ones(1, 18, 1, device=direction.device)
        for i in range(min(6, end_layer)):
            if i >= start_layer:
                layer_weights[:, i, :] = 1.2  # 저해상도 레이어에 1.2배 (이전 1.5에서 감소)
        for i in range(6, min(12, end_layer)):
            if i >= start_layer:
                layer_weights[:, i, :] = 0.8  # 중간 레이어는 0.8배 (이전 1.0에서 감소)
        for i in range(12, end_layer):
            if i >= start_layer:
                layer_weights[:, i, :] = 0.3  # 고해상도 레이어는 0.3배 (이전 0.5에서 감소)
        
        direction = direction * layer_weights
    
    # 실제 적용 전에 방향 벡터의 효과를 확인하기 위해 더 큰 스케일 사용
    # InterfaceGAN은 보통 factor가 1.0~5.0 범위에서 작동함
    effective_strength = strength
    
    # InterfaceGAN의 방향 벡터는 보통 "여성 -> 남성" 방향이지만,
    # 일부는 반대일 수 있으므로 reverse 옵션으로 조정 가능
    if gender == 'male':
        # 남성 방향: reverse가 True면 반대 방향, False면 원래 방향
        if reverse:
            w_edited = w_latent - direction * effective_strength
        else:
            w_edited = w_latent + direction * effective_strength
    elif gender == 'female':
        # 여성 방향: reverse가 True면 원래 방향, False면 반대 방향
        if reverse:
            w_edited = w_latent + direction * effective_strength
        else:
            w_edited = w_latent - direction * effective_strength
    else:
        # 알 수 없는 값은 그대로 반환
        print(f"⚠️ 경고: 알 수 없는 성별 값 '{gender}'. 'neutral'로 처리합니다.")
        return w_latent
    
    # 변경량 확인 (디버깅)
    change_norm = torch.norm(w_edited - w_latent).item()
    edited_norm = torch.norm(w_edited).item()
    reverse_str = " (부호 반전)" if reverse else ""
    layer_str = f" (레이어 {start_layer}-{end_layer-1})" if layer_range else ""
    print(f"🔧 성별 적용: {gender} (강도: {strength:.2f}{reverse_str}{layer_str})")
    print(f"    원본 norm: {original_norm:.4f} -> 수정 후 norm: {edited_norm:.4f}")
    print(f"    변경량 norm: {change_norm:.4f}")
    print(f"    상대적 변화: {(change_norm / original_norm * 100):.2f}%")
    
    return w_edited


# === 메인 실행 함수 ===
def main():
    parser = argparse.ArgumentParser(
        description="부모 얼굴 이미지로부터 자녀 얼굴을 생성합니다.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python inference.py --father_path father.jpg --mother_path mother.jpg --output_path child.png
  python inference.py --father_path father.jpg --mother_path mother.jpg --gender male --gender_strength 0.5
  python inference.py --father_path father.jpg --mother_path mother.jpg --gender female --gender_strength 0.7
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
    parser.add_argument("--save_comparison", action='store_true',
                        help="부모-자녀 비교 이미지 저장 여부")
    parser.add_argument("--gender", type=str, default='neutral',
                        choices=['male', 'female', 'neutral'],
                        help="생성할 자녀의 성별 (기본: neutral). male: 남성, female: 여성, neutral: 모델 기본값")
    parser.add_argument("--gender_strength", type=float, default=1.5,
                        help="성별 방향 벡터 강도 (0.0~10.0, 기본: 1.5). 높을수록 성별 특징이 강함")
    parser.add_argument("--gender_reverse", action='store_true', default=True,
                        help="성별 방향 벡터의 부호를 반대로 적용 (기본: True, 이 방향 벡터는 reverse 필요)")
    parser.add_argument("--gender_no_reverse", action='store_true',
                        help="성별 방향 벡터의 부호 반전을 사용하지 않음 (reverse=False)")
    parser.add_argument("--gender_layers", type=str, default="0-5",
                        help="성별 방향 벡터를 적용할 레이어 범위 (기본: 0-5, 저해상도 레이어만). 'all'이면 모든 레이어")
    
    args = parser.parse_args()
    
    # 설정
    cfg = Config()
    
    print("\n" + "="*60)
    print("GeneX-Proj: 자녀 얼굴 생성")
    print("="*60)
    print(f"디바이스: {cfg.DEVICE}")
    print(f"성별 설정: {args.gender} (강도: {args.gender_strength})")
    
    # 1. 모델 로드
    e4e_encoder, stylegan_generator, inheritance_mlp = load_inference_models(cfg, args.checkpoint)
    
    # 1-1. 성별 방향 벡터 로드 (성별 제어 사용 시)
    gender_direction = None
    if args.gender != 'neutral':
        gender_direction = load_gender_direction(cfg.GENDER_BOUNDARY_PATH, cfg.DEVICE)
        if gender_direction is None:
            print("⚠️ 성별 방향 벡터를 로드할 수 없어 'neutral' 모드로 진행합니다.")
            args.gender = 'neutral'
    
    # 1-2. 나이 방향 벡터 로드 (age.npy) - 비활성화
    age_direction = None
    # age_npy_path = './pretrained_models/age.npy'
    # 
    # if os.path.exists(age_npy_path):
    #     # 기존에 있던 load_gender_direction 함수를 재활용해서 로드합니다 (형태가 같음)
    #     age_direction = load_gender_direction(age_npy_path, cfg.DEVICE)
    #     if age_direction is not None:
    #         print(f"[OK] 나이 벡터(age.npy) 로드 완료")
    # else:
    #     print(f"⚠️ 경고: {age_npy_path} 파일이 없습니다. 나이 조절을 건너뜁니다.")
    
    # 2. 이미지 변환 설정
    # align_face에서 이미 256x256으로 리사이즈하므로 Resize는 제거
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # 3. 부모 이미지 로드 (자동 얼굴 정렬 적용)
    print("\n📸 부모 이미지 자동 정렬 및 로딩 중...")
    try:
        father_img = preprocess_image(args.father_path, transform, cfg.DEVICE, use_alignment=True)
        mother_img = preprocess_image(args.mother_path, transform, cfg.DEVICE, use_alignment=True)
        print(f"[OK] 아버지: {args.father_path} (자동 정렬 완료)")
        print(f"[OK] 어머니: {args.mother_path} (자동 정렬 완료)")
    except FileNotFoundError as e:
        print(f"❌ 오류: {e}")
        return
    
    # 4. 자녀 얼굴 생성
    print(f"\n자녀 얼굴 생성 중... (샘플 수: {args.num_samples}, 다양성: {args.diversity})")
    
    with torch.no_grad():
        # W+ 인코딩
        _, w_father = e4e_encoder(father_img, randomize_noise=False, return_latents=True)
        _, w_mother = e4e_encoder(mother_img, randomize_noise=False, return_latents=True)
        
        # 여러 샘플 생성
        generated_children = []
        
        for i in range(args.num_samples):
            # 자녀 W+ 예측
            w_child_pred = inheritance_mlp(w_father, w_mother)
            
            # 성별 방향 벡터 적용
            if args.gender != 'neutral' and gender_direction is not None:
                # 레이어 범위 파싱
                if args.gender_layers.lower() == 'all':
                    layer_range = None  # 모든 레이어
                else:
                    try:
                        start, end = map(int, args.gender_layers.split('-'))
                        layer_range = (start, end + 1)  # end는 포함되도록 +1
                    except:
                        print(f"⚠️ 경고: 잘못된 레이어 범위 '{args.gender_layers}'. 기본값(0-17) 사용")
                        layer_range = (0, 18)
                
                # reverse 옵션 결정 (--gender_no_reverse가 있으면 False, 아니면 기본값 True)
                use_reverse = args.gender_reverse and not args.gender_no_reverse
                
                print(f"\n🎯 성별 방향 벡터 적용 중... ({args.gender}, 강도: {args.gender_strength})")
                w_child_pred = apply_gender_direction(
                    w_child_pred, 
                    gender_direction, 
                    args.gender, 
                    args.gender_strength,
                    reverse=use_reverse,
                    layer_range=layer_range
                )
            elif args.gender != 'neutral':
                print(f"⚠️ 경고: 성별 방향 벡터가 없어 성별 제어를 적용할 수 없습니다.")
            
            # 나이 조절 (회춘 적용: 어리게 만들기) - 비활성화
            # if age_direction is not None:
            #     # ⭐ 핵심: 강도(Strength) 조절
            #     # (-) 마이너스 값: 어려짐 / (+) 플러스 값: 늙음
            #     # 부모가 50~60대라면 -5.0 ~ -8.0 정도로 아주 강하게 주세요!
            #     young_strength = -5.0
            #     
            #     print(f"👶 자식 얼굴 어려지게 만드는 중... (강도: {young_strength})")
            #     
            #     # 단순히 벡터를 더해줍니다 (모든 레이어에 적용해야 주름+얼굴형 다 바뀜)
            #     w_child_pred = w_child_pred + (age_direction * young_strength)
            
            # 다양성 추가 (확률적 출력이 아닌 경우 노이즈로 다양성 부여)
            if args.diversity > 0:
                noise = torch.randn_like(w_child_pred) * args.diversity
                w_child_final = w_child_pred + noise
            else:
                w_child_final = w_child_pred
            
            # 이미지 생성 (stylegan2-ada synthesis는 텐서를 직접 받음)
            child_img = stylegan_generator.synthesis(w_child_final, noise_mode='const')
            # 256x256으로 리사이즈
            child_img = F.interpolate(child_img, size=(cfg.IMG_SIZE, cfg.IMG_SIZE), mode='bilinear', align_corners=False)
            generated_children.append(child_img)
        
        # 결과 저장
        if args.num_samples == 1:
            # 단일 이미지 저장
            child_img = tensor_to_image(generated_children[0])
            output_image = transforms.ToPILImage()(child_img.squeeze(0).cpu())
            output_image.save(args.output_path)
            print(f"\n✅ 생성 완료: {args.output_path}")
            
        else:
            # 여러 샘플을 그리드로 저장
            children_grid = torch.cat(generated_children, dim=0)
            children_grid = tensor_to_image(children_grid)
            
            # 그리드 저장
            grid_path = args.output_path.replace('.png', '_grid.png')
            save_image(children_grid, grid_path, nrow=min(4, args.num_samples), padding=2)
            print(f"\n✅ {args.num_samples}개 샘플 생성 완료: {grid_path}")
        
        # 비교 이미지 저장 (선택)
        if args.save_comparison:
            # 부모 이미지도 [0, 1] 범위로 변환 (전처리에서 [-1, 1]로 정규화되었으므로)
            father_img_normalized = tensor_to_image(father_img)
            mother_img_normalized = tensor_to_image(mother_img)
            child_img_normalized = tensor_to_image(generated_children[0])
            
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