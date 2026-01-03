# train.py - Enhanced Version

# 경고 메시지 숨기기
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.utils import save_image
import lpips
from tqdm import tqdm
import os
import sys
import argparse
import random
import numpy as np
from datetime import datetime
import json
import glob

# GPU 아키텍처 설정 (Colab A100 환경 감지 및 최적화)
IS_COLAB = 'COLAB_GPU' in os.environ or 'google.colab' in str(sys.modules.keys())

# Colab A100 환경에서는 CUDA 아키텍처 설정 제거 (자동 감지)
# A100은 8.0, 로컬 환경은 필요시 설정
if not IS_COLAB:
    # 로컬 환경: GPU에 맞게 설정 (예: RTX 3090 = 8.6, A100 = 8.0)
    if 'TORCH_CUDA_ARCH_LIST' not in os.environ:
        os.environ['TORCH_CUDA_ARCH_LIST'] = '8.6'  # 기본값 (RTX 30/40 시리즈)
else:
    # Colab 환경: 자동 감지 사용, 환경 변수 제거
    if 'TORCH_CUDA_ARCH_LIST' in os.environ:
        del os.environ['TORCH_CUDA_ARCH_LIST']

# 경로 설정 (e4e와 stylegan2를 sys.path에 추가)
project_root = os.path.dirname(os.path.abspath(__file__))
e4e_path = os.path.join(project_root, 'e4e')
sys.path.insert(0, e4e_path)  # e4e 폴더를 가장 먼저 검색
sys.path.append('stylegan2')

# --- 직접 구현한 모듈 임포트 ---
from my_dataloader import FamilyDataset
from my_models import InheritanceMLP
from logging_script import TrainingLogger

# --- 클론한 외부 저장소 임포트 ---
from models.psp import pSp  # e4e 경로가 추가되어서 직접 import 가능
from criteria.id_loss import IDLoss  # e4e 경로가 추가되어서 직접 import 가능
from stylegan2 import legacy


# --- 하이퍼파라미터 및 경로 설정 ---
class Config:
    # 경로 설정 (Colab 환경 자동 감지)
    # 프로젝트 루트 경로
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    
    # 기본 경로 (상대 경로)
    DATASET_MAP_PATH = os.path.join(PROJECT_ROOT, 'data', 'ff_database_map.csv')
    E4E_CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, 'pretrained_models', 'e4e_ffhq_encode.pt')
    STYLEGAN2_CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, 'pretrained_models', 'ffhq.pkl')
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'checkpoints')
    SAMPLE_DIR = os.path.join(PROJECT_ROOT, 'generated_samples')
    LOG_DIR = os.path.join(PROJECT_ROOT, 'logs')

    # 데이터 설정
    IMG_SIZE = 256
    # 배치 사이즈: GPU 환경에 따라 자동 조정
    BATCH_SIZE = 4  # 기본값 (8GB GPU)
    VAL_SPLIT = 0.1  # 검증 데이터 비율
    NUM_WORKERS = 2  # 기본값
    
    # 디바이스 설정
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # A100 GPU 최적화 설정
    USE_MIXED_PRECISION = False  # Mixed Precision Training (FP16/BF16)
    USE_TF32 = True  # TensorFloat-32 (A100 최적화)
    USE_CUDNN_BENCHMARK = True  # cuDNN 벤치마킹 (성능 향상)
    
    @classmethod
    def detect_gpu_and_optimize(cls):
        """GPU 환경 감지 및 자동 최적화"""
        if not torch.cuda.is_available():
            return
        
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3  # GB
        
        print(f"[GPU 감지] {gpu_name} ({gpu_memory:.1f} GB)")
        
        # A100 감지 (Colab Pro+)
        if 'A100' in gpu_name or gpu_memory >= 40:
            print("[A100 최적화 적용]")
            # A100 메모리 크기에 따라 배치 사이즈 조정
            # 80GB는 보통 79-80GB로 표시됨
            if gpu_memory >= 70 or '80GB' in gpu_name:
                cls.BATCH_SIZE = 32  # A100 80GB: 배치 사이즈 32
                print(f"  - A100 80GB 감지: 배치 사이즈 32 사용")
            else:
                cls.BATCH_SIZE = 16  # A100 40GB: 배치 사이즈 16
                print(f"  - A100 40GB 감지: 배치 사이즈 16 사용")
            cls.NUM_WORKERS = 8  # A100: 더 많은 워커 사용 가능
            cls.USE_MIXED_PRECISION = True  # FP16/BF16 활성화
            cls.USE_TF32 = True  # TF32 활성화
            cls.USE_CUDNN_BENCHMARK = True
            print(f"  - 배치 사이즈: {cls.BATCH_SIZE}")
            print(f"  - 워커 수: {cls.NUM_WORKERS}")
            print(f"  - Mixed Precision: {cls.USE_MIXED_PRECISION}")
            print(f"  - TF32: {cls.USE_TF32}")
        # V100 감지
        elif 'V100' in gpu_name or (gpu_memory >= 16 and gpu_memory < 40):
            print("[V100 최적화 적용]")
            cls.BATCH_SIZE = 8
            cls.NUM_WORKERS = 4
            cls.USE_MIXED_PRECISION = True
            cls.USE_TF32 = False  # V100은 TF32 미지원
            cls.USE_CUDNN_BENCHMARK = True
        # T4 감지 (Colab 무료)
        elif 'T4' in gpu_name or (gpu_memory >= 12 and gpu_memory < 16):
            print("[T4 최적화 적용]")
            cls.BATCH_SIZE = 6
            cls.NUM_WORKERS = 2
            cls.USE_MIXED_PRECISION = True
            cls.USE_TF32 = False
            cls.USE_CUDNN_BENCHMARK = True
        # 일반 GPU (8GB 이하)
        else:
            print(f"[일반 GPU] 배치 사이즈: {cls.BATCH_SIZE} (기본값)")
            cls.USE_MIXED_PRECISION = False
            cls.USE_TF32 = False
            cls.USE_CUDNN_BENCHMARK = True
        
        # PyTorch 최적화 설정 적용
        if cls.USE_TF32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("  - TF32 활성화됨")
        
        if cls.USE_CUDNN_BENCHMARK:
            torch.backends.cudnn.benchmark = True
            print("  - cuDNN 벤치마킹 활성화됨")

    # Phase 1 설정 (MLP만 학습) - 본격 학습 모드
    PHASE1_EPOCHS = 50  # 본격 학습: 50 epoch
    PHASE1_LR = 1e-4
    PHASE1_SCHEDULER_PATIENCE = 5  # 본격 학습: 5 epoch까지 기다림
    PHASE1_SCHEDULER_FACTOR = 0.5

    # Phase 2 설정 (전체 미세조정)
    PHASE2_EPOCHS = 100
    PHASE2_LR_MLP = 1e-5
    PHASE2_LR_ENCODER = 2e-7
    
    # 손실 가중치 (검증 완료: baseline 조합 - 최적 성능)
    W_LATENT = 3.0      # W+ 공간 MSE 손실 (얼굴 구조 학습)
    W_LPIPS = 1.0       # LPIPS 지각 손실 (이미지 품질)
    W_IDENTITY = 0.3    # Identity 손실 (얼굴 유사도) - 증가: 부모 특징 학습 강화
    
    # 단계적 학습 설정
    USE_PROGRESSIVE_TRAINING = True  # 단계적 학습 사용 여부
    IDENTITY_START_EPOCH = 10        # Identity Loss 시작 epoch (10 epoch 이후)
    IDENTITY_MAX_EPOCH = 25          # Identity Loss 최대값 도달 epoch (25 epoch에서 최대값)
    # Epoch 1-10 (형태 학습) + Epoch 11-25 (점진적 유사도 학습) + Epoch 26-50 (최대값 유지)
    
    # 학습 안정화
    GRAD_CLIP = 1.0     # Gradient clipping
    SEED = 42           # 재현성을 위한 시드
    
    # 빠른 테스트 모드 (품질 확인용)
    QUICK_TEST_MODE = False  # True: 빠른 테스트, False: 본격 학습 (검증 완료된 가중치로 본격 학습)
    QUICK_TEST_MAX_SAMPLES = 1000  # 빠른 테스트 시 사용할 최대 샘플 수
    QUICK_TEST_EPOCHS = 10  # 빠른 테스트 시 epoch 수
    
    # 검증 및 저장 - 본격 학습 모드
    VAL_EVERY = 1       # 본격 학습: 매 epoch마다 검증
    SAVE_EVERY = 5      # 본격 학습: 5 epoch마다 체크포인트 저장
    SAMPLE_EVERY = 1    # 본격 학습: 매 epoch마다 샘플 이미지 생성
    NUM_SAMPLES = 4     # 본격 학습: 샘플 4개 생성
    
    # 빠른 테스트 모드 설정 (QUICK_TEST_MODE가 True일 때 적용)
    def get_val_every(self):
        return 3 if self.QUICK_TEST_MODE else 1
    
    def get_sample_every(self):
        return 5 if self.QUICK_TEST_MODE else 1
    
    def get_phase1_epochs(self):
        return self.QUICK_TEST_EPOCHS if self.QUICK_TEST_MODE else self.PHASE1_EPOCHS
    
    # 조기 종료 (Progressive Training 완료 후에만 활성화)
    EARLY_STOP_PATIENCE = 10  # 본격 학습: 10 epoch 개선 없으면 종료
    MIN_EPOCHS_BEFORE_EARLY_STOP = 40  # 최소 epoch 보장 (40 epoch까지는 무조건 학습)
    
    # 체크포인트 재개 (Resume)
    RESUME_FROM = 'auto'  # None이면 새로 시작, 경로 지정하면 해당 체크포인트에서 재개
    # 예시: RESUME_FROM = './checkpoints/best_mlp_phase1.pt'
    # 예시: RESUME_FROM = './checkpoints/mlp_phase1_epoch_10.pt'
    # 예시: RESUME_FROM = 'auto'  # 자동으로 최신 체크포인트 찾기 (best 우선, 없으면 최신 epoch)
    
    # MLP 설정
    MLP_HIDDEN_DIM = 512
    MLP_DROPOUT = 0.1
    MLP_USE_FILM = True
    MLP_USE_ATTENTION = True

# ============================================
# 유틸리티 함수들
# ============================================

def set_seed(seed):
    """재현성을 위한 시드 고정"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_config(cfg, save_path):
    """설정을 JSON 파일로 저장"""
    config_dict = {k: str(v) for k, v in cfg.__dict__.items() if not k.startswith('_')}
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)


def tensor_to_image(tensor):
    """[-1, 1] 범위의 텐서를 [0, 1] 범위로 변환"""
    return (tensor.clamp(-1, 1) + 1) / 2


# write_live_metrics는 logging_script.py로 이동됨


# === 헬퍼 함수: 모델 로드 ===
def load_models(cfg):
    """사전학습된 모델들을 로드"""
    print("Loading pre-trained models...")

    # e4e 인코더 로드 (버그 수정: weights_only 파라미터 제거)
    ckpt = torch.load(cfg.E4E_CHECKPOINT_PATH, map_location='cpu')
    opts = ckpt['opts']
    opts['checkpoint_path'] = cfg.E4E_CHECKPOINT_PATH
    opts = argparse.Namespace(**opts)
    e4e_encoder = pSp(opts).to(cfg.DEVICE)
    e4e_encoder.eval()
    print("[OK] e4e encoder loaded.")

    # StyleGAN2-ada decoder 로드 (e4e encoder와 호환 가능)
    with open(cfg.STYLEGAN2_CHECKPOINT_PATH, 'rb') as f:
        stylegan_generator = legacy.load_network_pkl(f)['G_ema'].to(cfg.DEVICE)
        stylegan_generator.eval()
    print("[OK] StyleGAN2-ada generator loaded.")

    # 상속 네트워크(MLP) 인스턴스 생성 (개선된 버전)
    inheritance_mlp = InheritanceMLP(
        num_layers=18,
        latent_dim=512,
        hidden_dim=cfg.MLP_HIDDEN_DIM,
        use_film=cfg.MLP_USE_FILM,
        use_attention=cfg.MLP_USE_ATTENTION,
        dropout=cfg.MLP_DROPOUT
    ).to(cfg.DEVICE)
    print("[OK] Enhanced InheritanceMLP initialized.")

    # LPIPS 손실 함수 로드
    lpips_loss_fn = lpips.LPIPS(net='alex').to(cfg.DEVICE).eval()
    print("[OK] LPIPS loss function loaded.")

    # Identity 손실 함수 로드 (ArcFace 기반) - 필수
    print("Identity Loss 로딩 중... (필수)")
    
    # 경로 문제 해결: model_paths를 프로젝트 루트 기준 절대 경로로 수정
    from configs.paths_config import model_paths
    project_root = os.path.dirname(os.path.abspath(__file__))
    
    # 상대 경로를 절대 경로로 변환
    if 'ir_se50' in model_paths and not os.path.isabs(model_paths['ir_se50']):
        model_paths['ir_se50'] = os.path.join(project_root, model_paths['ir_se50'])
    
    # 파일 존재 확인
    ir_se50_path = model_paths['ir_se50']
    if not os.path.exists(ir_se50_path):
        print(f"\n❌ 오류: 필요한 모델 파일을 찾을 수 없습니다!")
        print(f"   경로: {ir_se50_path}")
        print(f"\n문제 해결 방법:")
        print(f"   1. {ir_se50_path} 파일이 있는지 확인")
        print(f"   2. 파일 이름: model_ir_se50.pth")
        print(f"   3. 위치: pretrained_models/ 폴더 안")
        print(f"   4. 이 파일은 ArcFace 모델입니다. e4e 프로젝트에서 다운로드 필요")
        raise FileNotFoundError(f"필수 파일이 없습니다: {ir_se50_path}")
    
    try:
        id_loss_fn = IDLoss().to(cfg.DEVICE).eval()
        print("[OK] Identity loss function loaded.")
        use_identity = True
    except Exception as e:
        print(f"\n❌ 오류: Identity loss 로드 실패!")
        print(f"   에러 메시지: {e}")
        print(f"\n문제 해결 방법:")
        print(f"   1. {ir_se50_path} 파일이 있는지 확인")
        print(f"   2. 파일이 손상되었는지 확인")
        print(f"   3. GPU 메모리가 부족한지 확인")
        raise RuntimeError("Identity Loss는 필수입니다. 로드에 실패했습니다.") from e

    return e4e_encoder, stylegan_generator, inheritance_mlp, lpips_loss_fn, id_loss_fn, use_identity


# ============================================
# 손실 함수 계산
# ============================================

def compute_metrics(w_pred, w_real, stylegan_gen):
    """
    예측 정확도 및 품질 지표 계산
    
    Args:
        w_pred: 예측된 W+ 벡터
        w_real: 실제 W+ 벡터  
        stylegan_gen: StyleGAN2 생성기
    
    Returns:
        metrics_dict: 지표 딕셔너리
    """
    metrics = {}
    
    # 1. W+ 공간 코사인 유사도
    w_pred_flat = w_pred.view(w_pred.size(0), -1)
    w_real_flat = w_real.view(w_real.size(0), -1)
    
    cosine_sim = F.cosine_similarity(w_pred_flat, w_real_flat, dim=1).mean()
    metrics['w_cosine_sim'] = cosine_sim.item()
    
    # 2. W+ 공간 MSE (손실이 아닌 지표)
    w_mse = nn.functional.mse_loss(w_pred, w_real)
    metrics['w_mse'] = w_mse.item()
    
    # 3. 생성된 이미지와 실제 이미지 비교 (선택적, 계산량 많음)
    with torch.no_grad():
        # StyleGAN2 synthesis는 FP32를 요구하므로 Mixed Precision 비활성화
        with torch.cuda.amp.autocast(enabled=False):
            # stylegan2-ada synthesis는 텐서를 직접 받음
            pred_img = stylegan_gen.synthesis(w_pred, noise_mode='const')
            pred_img = F.interpolate(pred_img, size=(256, 256), mode='bilinear', align_corners=False)  # 256x256으로 리사이즈
            real_img = stylegan_gen.synthesis(w_real, noise_mode='const')
            real_img = F.interpolate(real_img, size=(256, 256), mode='bilinear', align_corners=False)  # 256x256으로 리사이즈
        
        # 이미지 공간 코사인 유사도
        pred_img_flat = pred_img.view(pred_img.size(0), -1)
        real_img_flat = real_img.view(real_img.size(0), -1)
        img_cosine_sim = F.cosine_similarity(pred_img_flat, real_img_flat, dim=1).mean()
        metrics['img_cosine_sim'] = img_cosine_sim.item()
        
        # 이미지 공간 MSE
        img_mse = nn.functional.mse_loss(pred_img, real_img)
        metrics['img_mse'] = img_mse.item()
    
    return metrics


def compute_losses(cfg, w_pred, w_real, stylegan_gen, lpips_fn, id_loss_fn, father_img=None, current_epoch=0):
    """
    통합 손실 함수 계산
    
    Args:
        cfg: Config 객체
        w_pred: 예측된 W+ (또는 mu, logvar, sample 튜플)
        w_real: 실제 W+
        stylegan_gen: StyleGAN2 생성기
        lpips_fn: LPIPS 손실 함수
        id_loss_fn: Identity 손실 함수 (None 가능)
        father_img: 아버지 이미지 (Identity loss 계산용, None 가능)
        current_epoch: 현재 epoch (단계적 학습용)
    
    Returns:
        total_loss, loss_dict
    """
    loss_dict = {}
    
    # Latent MSE Loss (결정론적 출력)
    latent_loss = nn.functional.mse_loss(w_pred, w_real)
    loss_dict['latent'] = latent_loss.item()
    w_for_image = w_pred
    
    # 3. LPIPS Loss (이미지 공간)
    # StyleGAN2 synthesis는 FP32를 요구하므로 Mixed Precision 비활성화
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=False):
            # stylegan2-ada synthesis는 텐서를 직접 받음
            img_real = stylegan_gen.synthesis(w_real, noise_mode='const')
            img_real = F.interpolate(img_real, size=(256, 256), mode='bilinear', align_corners=False)  # 256x256으로 리사이즈
    with torch.cuda.amp.autocast(enabled=False):
        img_pred = stylegan_gen.synthesis(w_for_image, noise_mode='const')
        img_pred = F.interpolate(img_pred, size=(256, 256), mode='bilinear', align_corners=False)  # 256x256으로 리사이즈
    
    lpips_loss = lpips_fn(img_pred, img_real).mean()
    loss_dict['lpips'] = lpips_loss.item()
    
    # 4. Identity Loss (얼굴 유사도) - 단계적 학습
    identity_loss = 0.0
    identity_weight = 0.0
    
    # Identity Loss는 계산은 하지만 가중치를 단계적으로 조정
    if id_loss_fn is not None and father_img is not None:
        # Identity Loss: (pred_img, real_img, father_img)
        # 생성된 자녀와 실제 자녀가 얼마나 같은 사람인지 측정
        identity_loss_val, _, _ = id_loss_fn(img_pred, img_real, father_img)
        identity_loss = identity_loss_val.mean()
        loss_dict['identity'] = identity_loss.item()
        
        # 단계적 학습: 현재 epoch에 따라 가중치 조정
        if cfg.USE_PROGRESSIVE_TRAINING:
            if current_epoch < cfg.IDENTITY_START_EPOCH:
                # 초기 단계: Identity Loss 가중치 0 (얼굴 형태 학습 우선)
                identity_weight = 0.0
            else:
                # 후기 단계: Identity Loss 점진적으로 증가
                # IDENTITY_MAX_EPOCH까지 점진적으로 증가 후, 그 이후는 최대값 유지
                if current_epoch >= cfg.IDENTITY_MAX_EPOCH:
                    # 최대값 유지
                    identity_weight = cfg.W_IDENTITY
                else:
                    # 점진적 증가: 시작 epoch부터 최대 epoch까지
                    ramp_epochs = cfg.IDENTITY_MAX_EPOCH - cfg.IDENTITY_START_EPOCH  # 20 epoch
                    elapsed_epochs = current_epoch - cfg.IDENTITY_START_EPOCH
                    progress = min(1.0, elapsed_epochs / ramp_epochs)
                    identity_weight = cfg.W_IDENTITY * progress
        else:
            identity_weight = cfg.W_IDENTITY
    else:
        loss_dict['identity'] = 0.0
    
    # 손실 정규화: 각 손실의 스케일 고려
    # Latent Loss는 보통 0.1~1.0, LPIPS는 0.1~0.8, Identity는 0.2~2.0
    # 따라서 각 손실을 대략 비슷한 스케일로 맞추기 위해 추가 정규화는 선택적
    
    # 총 손실 계산
    total_loss = (cfg.W_LATENT * latent_loss + 
                  cfg.W_LPIPS * lpips_loss +
                  identity_weight * identity_loss)
    
    loss_dict['total'] = total_loss.item()
    
    return total_loss, loss_dict


# ============================================
# 검증 함수
# ============================================

def validate(cfg, e4e_encoder, inheritance_mlp, stylegan_gen, lpips_fn, id_loss_fn, val_loader, current_epoch=0):
    """검증 데이터셋에 대한 평가"""
    inheritance_mlp.eval()
    total_losses = {'latent': 0, 'lpips': 0, 'identity': 0, 'total': 0}
    num_batches = 0
    
    with torch.no_grad():
        for batch_idx, (father_img, mother_img, child_img) in enumerate(val_loader):
            # 데이터 로드 실패 시 에러 발생 (정확도에 영향)
            if father_img is None or mother_img is None or child_img is None:
                raise RuntimeError(
                    f"검증 데이터 로드 실패! 배치 인덱스 {batch_idx}의 샘플이 None입니다. "
                    f"이는 이미지 파일 경로 문제 또는 손상된 데이터를 의미합니다. "
                    f"정확도에 영향을 주므로 검증을 중단합니다. "
                    f"데이터셋을 확인하고 매핑 파일을 재생성하세요."
                )
            
            father_img = father_img.to(cfg.DEVICE)
            mother_img = mother_img.to(cfg.DEVICE)
            child_img = child_img.to(cfg.DEVICE)
            
            # W+ 인코딩
            _, w_father = e4e_encoder(father_img, randomize_noise=False, return_latents=True)
            _, w_mother = e4e_encoder(mother_img, randomize_noise=False, return_latents=True)
            _, w_child_real = e4e_encoder(child_img, randomize_noise=False, return_latents=True)
            
            # 예측
            w_pred = inheritance_mlp(w_father, w_mother)
            
            # 손실 계산 (Identity Loss를 위해 father_img 전달, 단계적 학습을 위해 current_epoch 전달)
            _, loss_dict = compute_losses(cfg, w_pred, w_child_real, stylegan_gen, lpips_fn, id_loss_fn, father_img, current_epoch)
            
            for key in total_losses.keys():
                total_losses[key] += loss_dict.get(key, 0)
            num_batches += 1
    
    # 평균 계산
    avg_losses = {k: v / num_batches for k, v in total_losses.items()}
    inheritance_mlp.train()
    
    return avg_losses


# ============================================
# 샘플 이미지 생성
# ============================================

def generate_samples(cfg, e4e_encoder, inheritance_mlp, stylegan_gen, val_loader, epoch, num_samples=4):
    """검증 데이터에서 샘플 이미지 생성 및 저장"""
    inheritance_mlp.eval()
    
    samples = []
    sample_count = 0
    for batch_idx, (father_img, mother_img, child_img) in enumerate(val_loader):
        # 데이터 로드 실패 시 에러 발생
        if father_img is None or mother_img is None or child_img is None:
            raise RuntimeError(
                f"샘플 생성 중 데이터 로드 실패! 배치 인덱스 {batch_idx}의 샘플이 None입니다. "
                f"샘플 이미지 생성도 정확도 검증의 일부이므로 데이터가 필요합니다."
            )
        
        samples.append((father_img, mother_img, child_img))
        sample_count += 1
        if len(samples) >= num_samples:
            break
    
    if not samples:
        raise RuntimeError(
            f"샘플 생성을 위한 데이터를 찾을 수 없습니다. "
            f"검증 데이터가 없거나 모두 None입니다. "
            f"샘플 이미지가 없으면 학습 진행 상황을 확인할 수 없습니다."
        )
    
    with torch.no_grad():
        result_images = []
        
        for father_img, mother_img, child_img in samples:
            father_img = father_img.to(cfg.DEVICE)
            mother_img = mother_img.to(cfg.DEVICE)
            child_img = child_img.to(cfg.DEVICE)
            
            # W+ 인코딩
            _, w_father = e4e_encoder(father_img, randomize_noise=False, return_latents=True)
            _, w_mother = e4e_encoder(mother_img, randomize_noise=False, return_latents=True)
            
            # 자녀 예측
            w_child_pred = inheritance_mlp(w_father, w_mother)
            
            # 이미지 생성 (StyleGAN2 synthesis는 FP32를 요구하므로 Mixed Precision 비활성화)
            with torch.cuda.amp.autocast(enabled=False):
                # stylegan2-ada synthesis는 텐서를 직접 받음
                pred_img = stylegan_gen.synthesis(w_child_pred, noise_mode='const')
                # 256x256으로 리사이즈
                pred_img = F.interpolate(pred_img, size=(256, 256), mode='bilinear', align_corners=False)
            
            # [아버지, 어머니, 실제 자녀, 예측 자녀] 순서로 배치
            row = torch.cat([
                father_img,
                mother_img,
                child_img,
                pred_img
            ], dim=0)
            result_images.append(row)
    
    # 그리드로 저장
    result_grid = torch.cat(result_images, dim=0)
    result_grid = tensor_to_image(result_grid)
    
    save_path = os.path.join(cfg.SAMPLE_DIR, f'epoch_{epoch:04d}.png')
    save_image(result_grid, save_path, nrow=4, padding=2)
    print(f"[OK] 샘플 이미지 저장: {save_path}")
    
    inheritance_mlp.train()


# ============================================
# Phase 1: MLP만 학습
# ============================================

def train_phase1(cfg, e4e_encoder, inheritance_mlp, stylegan_gen, lpips_fn, id_loss_fn, train_loader, val_loader, scaler=None):
    """Phase 1: MLP만 학습 (e4e 고정)"""
    print("\n" + "="*60)
    print("Phase 1: Training Inheritance Network Only")
    print("="*60)
    
    # e4e 인코더 고정
    for param in e4e_encoder.parameters():
        param.requires_grad = False

    # StyleGAN2 생성기 고정
    for param in stylegan_gen.parameters():
        param.requires_grad = False
    
    # Optimizer 및 Scheduler
    optimizer = optim.Adam(inheritance_mlp.parameters(), lr=cfg.PHASE1_LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=cfg.PHASE1_SCHEDULER_FACTOR, 
        patience=cfg.PHASE1_SCHEDULER_PATIENCE,
        verbose=False  # 경고 방지
    )
    
    # 학습 기록 초기화
    best_val_loss = float('inf')
    patience_counter = 0
    
    # 학습 로깅 초기화
    logger = TrainingLogger(cfg.LOG_DIR)
    train_history = logger.load_history()  # 기존 기록 로드
    
    start_epoch = 1  # 시작 epoch (기본값: 1)
    
    # ============================================
    # 체크포인트에서 재개 (Resume)
    # ============================================
    resume_path = None
    
    if cfg.RESUME_FROM is not None:
        if cfg.RESUME_FROM.lower() == 'auto':
            # 자동 모드: best_mlp_phase1.pt 우선, 없으면 최신 epoch 체크포인트 찾기
            best_path = os.path.join(cfg.OUTPUT_DIR, 'best_mlp_phase1.pt')
            if os.path.exists(best_path):
                resume_path = best_path
                print(f"🔄 자동 모드: 베스트 체크포인트 발견 → {resume_path}")
            else:
                # 최신 epoch 체크포인트 찾기
                pattern = os.path.join(cfg.OUTPUT_DIR, 'mlp_phase1_epoch_*.pt')
                checkpoint_files = glob.glob(pattern)
                if checkpoint_files:
                    # epoch 번호 기준으로 정렬
                    checkpoint_files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
                    resume_path = checkpoint_files[-1]  # 가장 최신 것
                    print(f"🔄 자동 모드: 최신 체크포인트 발견 → {resume_path}")
        else:
            # 직접 경로 지정
            resume_path = cfg.RESUME_FROM
    
    # 체크포인트 로드
    if resume_path and os.path.exists(resume_path):
        print(f"\n🔄 체크포인트에서 학습 재개: {resume_path}")
        try:
            checkpoint = torch.load(resume_path, map_location=cfg.DEVICE)
            
            # 모델 가중치 로드
            if 'model_state_dict' in checkpoint:
                inheritance_mlp.load_state_dict(checkpoint['model_state_dict'])
                print("  [OK] 모델 가중치 로드 완료")
            else:
                # 오래된 형식: state_dict만 있는 경우
                inheritance_mlp.load_state_dict(checkpoint)
                print("  [OK] 모델 가중치 로드 완료 (오래된 형식)")
            
            # 옵티마이저 상태 로드
            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                print("  [OK] 옵티마이저 상태 로드 완료")
            
            # 스케줄러 상태 로드
            if 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                print("  [OK] 스케줄러 상태 로드 완료")
            
            # epoch 및 학습 상태 로드
            if 'epoch' in checkpoint:
                start_epoch = checkpoint['epoch'] + 1  # 다음 epoch부터 시작
                print(f"  [OK] Epoch {checkpoint['epoch']}까지 완료 → Epoch {start_epoch}부터 재개")
            
            if 'best_val_loss' in checkpoint:
                best_val_loss = checkpoint['best_val_loss']
                print(f"  [OK] 베스트 검증 손실: {best_val_loss:.6f}")
            
            if 'patience_counter' in checkpoint:
                patience_counter = checkpoint['patience_counter']
                print(f"  [OK] 조기 종료 카운터: {patience_counter}/{cfg.EARLY_STOP_PATIENCE}")
            
            if 'train_history' in checkpoint:
                # 기존 기록을 logger에 로드
                logger.history = checkpoint['train_history']
                train_history = logger.history
                logger.save_history()  # 파일에도 저장
                print(f"  [OK] 학습 기록 로드 완료 ({len(train_history)}개 epoch)")
            
            print(f"✅ 체크포인트 재개 완료! Epoch {start_epoch}부터 학습 시작")
            
        except Exception as e:
            print(f"  [WARN]  체크포인트 로드 실패: {e}")
            print(f"  → 새로 시작합니다...")
            start_epoch = 1
    else:
        if cfg.RESUME_FROM is not None:
            print(f"[WARN]  체크포인트를 찾을 수 없습니다: {resume_path}")
            print(f"  → 새로 시작합니다...")
        else:
            print(f"[START] 새로운 학습 시작")

    inheritance_mlp.train()
    
    for epoch in range(start_epoch, cfg.PHASE1_EPOCHS + 1):
        epoch_losses = {'latent': 0, 'lpips': 0, 'identity': 0, 'total': 0}
        num_batches = 0
        
        # 학습 루프
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.PHASE1_EPOCHS}")
        for batch_idx, (father_img, mother_img, child_img) in enumerate(loop):
            # 데이터 로드 실패 시 에러 발생 (정확도에 영향)
            if father_img is None or mother_img is None or child_img is None:
                raise RuntimeError(
                    f"데이터 로드 실패! 배치 인덱스 {batch_idx}의 샘플이 None입니다. "
                    f"이는 이미지 파일 경로 문제 또는 손상된 데이터를 의미합니다. "
                    f"정확도에 영향을 주므로 학습을 중단합니다. "
                    f"데이터셋을 확인하고 매핑 파일을 재생성하세요."
                )
            
            father_img = father_img.to(cfg.DEVICE)
            mother_img = mother_img.to(cfg.DEVICE)
            child_img = child_img.to(cfg.DEVICE)

            optimizer.zero_grad()

            # W+ 인코딩 (e4e는 고정, 항상 FP32)
            with torch.no_grad():
                _, w_father = e4e_encoder(father_img, randomize_noise=False, return_latents=True)
                _, w_mother = e4e_encoder(mother_img, randomize_noise=False, return_latents=True)
                _, w_child_real = e4e_encoder(child_img, randomize_noise=False, return_latents=True)
            
            # Mixed Precision Training 적용
            if cfg.USE_MIXED_PRECISION and scaler is not None:
                with torch.cuda.amp.autocast():
                    # 자녀 W+ 예측
                    w_pred = inheritance_mlp(w_father, w_mother)
                    
                    # 손실 계산 (Identity Loss를 위해 father_img 전달, 단계적 학습을 위해 epoch 전달)
                    loss, loss_dict = compute_losses(cfg, w_pred, w_child_real, stylegan_gen, lpips_fn, id_loss_fn, father_img, epoch)
                
                # 역전파 (Mixed Precision)
                scaler.scale(loss).backward()
                
                # Gradient clipping (Mixed Precision)
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(inheritance_mlp.parameters(), cfg.GRAD_CLIP)
                
                # 옵티마이저 스텝 (Mixed Precision)
                scaler.step(optimizer)
                scaler.update()
            else:
                # 일반 학습 (FP32)
                # 자녀 W+ 예측
                w_pred = inheritance_mlp(w_father, w_mother)
                
                # 손실 계산
                loss, loss_dict = compute_losses(cfg, w_pred, w_child_real, stylegan_gen, lpips_fn, id_loss_fn, father_img, epoch)
                
                # 역전파
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(inheritance_mlp.parameters(), cfg.GRAD_CLIP)
                
                optimizer.step()

            # 손실 누적
            for key in epoch_losses.keys():
                epoch_losses[key] += loss_dict.get(key, 0)
            num_batches += 1
            
            # 메모리 정리 (매 50 배치마다)
            if num_batches % 50 == 0:
                torch.cuda.empty_cache()
            
            # 진행 상황 표시 (손실 정보 추가)
            if num_batches % 10 == 0:  # 10 배치마다 지표 표시
                # 단계적 학습 정보 계산
                identity_weight_info = ""
                if cfg.USE_PROGRESSIVE_TRAINING:
                    if epoch < cfg.IDENTITY_START_EPOCH:
                        identity_weight_info = " [IdW:0.0 형태]"
                    else:
                        if epoch >= cfg.IDENTITY_MAX_EPOCH:
                            identity_weight = cfg.W_IDENTITY
                            identity_weight_info = f" [IdW:{identity_weight:.2f} 최대]"
                        else:
                            ramp_epochs = cfg.IDENTITY_MAX_EPOCH - cfg.IDENTITY_START_EPOCH
                            elapsed_epochs = epoch - cfg.IDENTITY_START_EPOCH
                            progress = min(1.0, elapsed_epochs / ramp_epochs)
                            identity_weight = cfg.W_IDENTITY * progress
                            identity_weight_info = f" [IdW:{identity_weight:.2f} 유사도]"
                
                loop.set_postfix({
                    'loss': f"{loss_dict['total']:.4f}",
                    'latent': f"{loss_dict.get('latent', 0):.4f}",
                    'lpips': f"{loss_dict.get('lpips', 0):.4f}",
                    'identity': f"{loss_dict.get('identity', 0):.4f}{identity_weight_info}"
                })
                # 최신 상태 한 줄 로깅
                logger.write_live_metrics(epoch, num_batches, len(train_loader), loss_dict)
        
        # Epoch 평균 손실
        avg_train_loss = {k: v / num_batches for k, v in epoch_losses.items()}
        
        # Epoch별 지표 출력
        print(f"\n{'='*80}")
        print(f"Epoch {epoch}/{cfg.PHASE1_EPOCHS} - 학습 완료")
        print(f"{'='*80}")
        print(f"📊 학습 손실:")
        print(f"   - Total Loss: {avg_train_loss['total']:.6f}")
        print(f"   - Latent MSE: {avg_train_loss['latent']:.6f}")
        print(f"   - LPIPS Loss: {avg_train_loss.get('lpips', 0):.6f}")
        print(f"   - Identity Loss: {avg_train_loss.get('identity', 0):.6f}")
        
        # 검증
        val_every = cfg.get_val_every()
        if epoch % val_every == 0:
            print(f"\n[Epoch {epoch}] 검증 중...")
            avg_val_loss = validate(cfg, e4e_encoder, inheritance_mlp, stylegan_gen, lpips_fn, id_loss_fn, val_loader, epoch)
            
            print(f"Train Loss: {avg_train_loss['total']:.4f} | Val Loss: {avg_val_loss['total']:.4f}")
            print(f"  - Latent: {avg_val_loss['latent']:.4f} | LPIPS: {avg_val_loss['lpips']:.4f}")
            
            # 단계적 학습 정보 출력 및 Identity 가중치 계산
            current_identity_weight = 0.0
            if cfg.USE_PROGRESSIVE_TRAINING:
                if epoch < cfg.IDENTITY_START_EPOCH:
                    progress = min(1.0, (epoch / cfg.IDENTITY_START_EPOCH))
                    current_identity_weight = 0.0
                    print(f"  - Identity: {avg_val_loss['identity']:.4f} (가중치: 0.0, 형태 학습 중 [{progress*100:.0f}%])")
                else:
                    if epoch >= cfg.IDENTITY_MAX_EPOCH:
                        current_identity_weight = cfg.W_IDENTITY
                        print(f"  - Identity: {avg_val_loss['identity']:.4f} (가중치: {current_identity_weight:.3f}, 최대값 도달)")
                    else:
                        ramp_epochs = cfg.IDENTITY_MAX_EPOCH - cfg.IDENTITY_START_EPOCH
                        elapsed_epochs = epoch - cfg.IDENTITY_START_EPOCH
                        progress = min(1.0, elapsed_epochs / ramp_epochs)
                        current_identity_weight = cfg.W_IDENTITY * progress
                        print(f"  - Identity: {avg_val_loss['identity']:.4f} (가중치: {current_identity_weight:.3f}, 유사도 학습 중 [{progress*100:.0f}%])")
            elif cfg.W_IDENTITY > 0:
                current_identity_weight = cfg.W_IDENTITY
                print(f"  - Identity: {avg_val_loss['identity']:.4f} (가중치: {current_identity_weight:.3f})")
            
            # 학습률 스케줄러
            scheduler.step(avg_val_loss['total'])
            current_lr = optimizer.param_groups[0]['lr']
            
            # 베스트 모델 저장
            if avg_val_loss['total'] < best_val_loss:
                best_val_loss = avg_val_loss['total']
                patience_counter = 0
                save_path = os.path.join(cfg.OUTPUT_DIR, 'best_mlp_phase1.pt')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': inheritance_mlp.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': best_val_loss,
                    'config': cfg.__dict__
                }, save_path)
                print(f"[OK] 베스트 모델 저장: {save_path}")
            else:
                patience_counter += 1
            
            # 기록 저장 (JSON 파일에 저장)
            logger.add_epoch_record(
                epoch=epoch,
                train_loss=avg_train_loss,
                val_loss=avg_val_loss,
                identity_weight=current_identity_weight,
                learning_rate=current_lr
            )
            train_history = logger.history  # 동기화
        
        # 주기적 체크포인트 저장 (재개를 위해 optimizer, epoch 등도 함께 저장)
        if epoch % cfg.SAVE_EVERY == 0:
            save_path = os.path.join(cfg.OUTPUT_DIR, f'mlp_phase1_epoch_{epoch}.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': inheritance_mlp.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_loss': best_val_loss,
                'patience_counter': patience_counter,
                'train_history': logger.history,
                'config': cfg.__dict__
            }, save_path)
            print(f"[OK] 체크포인트 저장: {save_path} (재개 가능)")
        
        # 샘플 이미지 생성
        sample_every = cfg.get_sample_every()
        if epoch % sample_every == 0:
            generate_samples(cfg, e4e_encoder, inheritance_mlp, stylegan_gen, val_loader, epoch, cfg.NUM_SAMPLES)
        
        # 조기 종료 (Progressive Training 완료 후에만 활성화)
        # Progressive Training 중에는 손실 함수 균형이 바뀌므로 조기 종료 비활성화
        min_epochs = cfg.MIN_EPOCHS_BEFORE_EARLY_STOP
        if cfg.USE_PROGRESSIVE_TRAINING:
            # Progressive Training이 완료된 후에만 조기 종료 활성화
            min_epochs = max(min_epochs, cfg.IDENTITY_MAX_EPOCH + 5)  # 최소 IDENTITY_MAX_EPOCH + 5 epoch 보장
        
        if epoch >= min_epochs and patience_counter >= cfg.EARLY_STOP_PATIENCE:
            print(f"\n조기 종료: {cfg.EARLY_STOP_PATIENCE} epoch 동안 개선 없음 (Epoch {epoch}에서 종료)")
            break
        elif epoch < min_epochs and patience_counter >= cfg.EARLY_STOP_PATIENCE:
            print(f"\n[조기 종료 대기] Progressive Training 완료 대기 중... (최소 Epoch {min_epochs}까지 학습 계속)")
            patience_counter = cfg.EARLY_STOP_PATIENCE - 1  # 카운터 리셋하여 계속 학습
    
    # 학습 기록 저장 (logger에서 자동 저장되지만, 최종 확인을 위해 다시 저장)
    logger.save_history()
    
    print("\n" + "="*60)
    print("Phase 1 Training Completed!")
    print(f"Best Validation Loss: {best_val_loss:.4f}")
    print("="*60)


# ============================================
# Phase 2: 전체 시스템 미세조정 (추후 구현)
# ============================================

def train_phase2(cfg, e4e_encoder, stylegan_gen, inheritance_mlp, lpips_fn, train_loader, val_loader):
    """Phase 2: 전체 시스템 미세조정 (e4e 인코더 포함)"""
    print("\n" + "="*60)
    print("Phase 2: Fine-tuning Full System")
    print("="*60)
    print("Phase 2는 추후 구현 예정입니다.")
    print("Phase 1 학습이 충분히 진행된 후 e4e 인코더까지 함께 미세조정합니다.")
    print("="*60)
    pass


# ============================================
# 메인 실행 함수
# ============================================

def main():
    """메인 학습 파이프라인"""
    
    # 설정 로드
    cfg = Config()
    
    # 디렉토리 생성
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    os.makedirs(cfg.SAMPLE_DIR, exist_ok=True)
    os.makedirs(cfg.LOG_DIR, exist_ok=True)
    
    # 시드 고정 (재현성)
    set_seed(cfg.SEED)
    print(f"Random seed set to {cfg.SEED}")
    
    # 설정 저장
    config_save_path = os.path.join(cfg.LOG_DIR, 'config.json')
    save_config(cfg, config_save_path)
    print(f"[OK] Config saved to {config_save_path}")
    
    # 경로 확인 및 출력
    print(f"\n[경로 확인]")
    print(f"프로젝트 루트: {cfg.PROJECT_ROOT}")
    print(f"현재 작업 디렉토리: {os.getcwd()}")
    print(f"데이터셋 맵: {cfg.DATASET_MAP_PATH}")
    print(f"데이터셋 맵 존재: {os.path.exists(cfg.DATASET_MAP_PATH)}")
    if not os.path.exists(cfg.DATASET_MAP_PATH):
        print(f"⚠️ 경고: 데이터셋 맵 파일을 찾을 수 없습니다!")
        print(f"   현재 디렉토리 파일 목록: {os.listdir('.')}")
        if os.path.exists('data'):
            print(f"   data 폴더 내용: {os.listdir('data')}")
        else:
            print(f"   data 폴더가 존재하지 않습니다!")
    
    # GPU 환경 감지 및 자동 최적화
    print(f"\n사용 디바이스: {cfg.DEVICE}")
    if cfg.DEVICE.type == 'cuda':
        Config.detect_gpu_and_optimize()
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    # Mixed Precision Training 설정
    scaler = None
    if cfg.USE_MIXED_PRECISION:
        scaler = torch.cuda.amp.GradScaler()
        print(f"[Mixed Precision] FP16/BF16 활성화됨")

    # 1. 모델 로드
    print("\n" + "="*60)
    print("모델 로딩 중...")
    print("="*60)
    e4e_encoder, stylegan_generator, inheritance_mlp, lpips_loss_fn, id_loss_fn, use_identity = load_models(cfg)
    
    if use_identity:
        print(f"[OK] Identity Loss 활성화됨 (가중치: {cfg.W_IDENTITY})")
    else:
        print(f"[WARN]  Identity Loss 비활성화됨")
    
    # 모델 파라미터 수 출력
    mlp_params = sum(p.numel() for p in inheritance_mlp.parameters() if p.requires_grad)
    print(f"\nInheritanceMLP 학습 가능 파라미터: {mlp_params:,}")

    # 2. 데이터 로더 준비
    print("\n" + "="*60)
    print("데이터셋 로딩 중...")
    print("="*60)
    
    transform = transforms.Compose([
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # 전체 데이터셋 로드
    full_dataset = FamilyDataset(mapping_file_path=cfg.DATASET_MAP_PATH, transform=transform)
    print(f"전체 데이터셋 크기: {len(full_dataset)}")
    
    # 빠른 테스트 모드: 데이터셋 제한
    if cfg.QUICK_TEST_MODE:
        original_size = len(full_dataset)
        # 랜덤 샘플링 (재현성을 위해 SEED 사용)
        import random
        random.seed(cfg.SEED)
        all_indices = list(range(len(full_dataset)))
        random.shuffle(all_indices)
        selected_indices = sorted(all_indices[:cfg.QUICK_TEST_MAX_SAMPLES])
        
        # Subset 생성
        from torch.utils.data import Subset
        full_dataset = Subset(full_dataset, selected_indices)
        print(f"[FAST] 빠른 테스트 모드: {len(full_dataset)}개 샘플 사용 (전체의 {len(full_dataset)/original_size*100:.1f}%)")
    else:
        print(f"[START] 본격 학습 모드: 전체 데이터셋 사용")
    
    # Train/Val 분리
    val_size = int(len(full_dataset) * cfg.VAL_SPLIT)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(cfg.SEED)
    )
    
    print(f"학습 데이터: {len(train_dataset)} | 검증 데이터: {len(val_dataset)}")
    
    # DataLoader 생성
    train_loader = DataLoader(
        train_dataset, 
        batch_size=cfg.BATCH_SIZE, 
        shuffle=True, 
        num_workers=cfg.NUM_WORKERS, 
        pin_memory=True,
        drop_last=True  # 배치 크기 일관성
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=cfg.BATCH_SIZE, 
        shuffle=False, 
        num_workers=cfg.NUM_WORKERS, 
        pin_memory=True
    )
    
    print(f"학습 배치 수: {len(train_loader)} | 검증 배치 수: {len(val_loader)}")
    
    # 3. Phase 1 학습 시작
    print("\n" + "="*60)
    if cfg.QUICK_TEST_MODE:
        print("Phase 1: Training Inheritance Network Only (빠른 테스트 모드)")
        print(f"  - Epoch: {cfg.get_phase1_epochs()}")
        print(f"  - 데이터셋: {len(train_loader.dataset)}개")
        print(f"  - 검증 빈도: {cfg.get_val_every()} epoch마다")
        print(f"  - 샘플 생성: {cfg.get_sample_every()} epoch마다")
    else:
        print("Phase 1: Training Inheritance Network Only")
    print("="*60)
    
    # 빠른 테스트 모드: epoch 수 조정
    original_epochs = cfg.PHASE1_EPOCHS
    if cfg.QUICK_TEST_MODE:
        cfg.PHASE1_EPOCHS = cfg.QUICK_TEST_EPOCHS
    
    # 4. Phase 1 학습 실행
    train_phase1(
        cfg, 
        e4e_encoder, 
        inheritance_mlp, 
        stylegan_generator, 
        lpips_loss_fn, 
        id_loss_fn, 
        train_loader, 
        val_loader,
        scaler=scaler
    )
    
    # 원래 epoch 수 복원
    if cfg.QUICK_TEST_MODE:
        cfg.PHASE1_EPOCHS = original_epochs
    
    # 4. Phase 2는 추후 구현
    # 베스트 모델 로드 후 Phase 2 실행
    # best_ckpt = torch.load(os.path.join(cfg.OUTPUT_DIR, 'best_mlp_phase1.pt'))
    # inheritance_mlp.load_state_dict(best_ckpt['model_state_dict'])
    # train_phase2(cfg, e4e_encoder, stylegan_generator, inheritance_mlp, lpips_loss_fn, train_loader, val_loader)
    
    print("\n" + "="*60)
    print("[DONE] 전체 학습 완료!")
    print("="*60)
    
    # 학습 완료 후 검증 단계
    print("\n" + "="*60)
    print("✅ 학습 완료 검증 시작")
    print("="*60)
    
    # 1. 베스트 모델 파일 존재 확인
    best_model_path = os.path.join(cfg.OUTPUT_DIR, 'best_mlp_phase1.pt')
    if os.path.exists(best_model_path):
        print(f"[OK] 베스트 모델 파일 존재: {best_model_path}")
        try:
            best_ckpt = torch.load(best_model_path, map_location='cpu')
            print(f"  - Epoch: {best_ckpt.get('epoch', 'N/A')}")
            print(f"  - Val Loss: {best_ckpt.get('val_loss', 'N/A'):.6f}")
            print(f"  - 모델 상태 딕셔너리 로드 성공")
        except Exception as e:
            print(f"  [WARN]  경고: 베스트 모델 파일 로드 실패 - {e}")
    else:
        print(f"[WARN]  경고: 베스트 모델 파일을 찾을 수 없습니다: {best_model_path}")
    
    # 2. 체크포인트 파일들 확인
    checkpoint_files = [f for f in os.listdir(cfg.OUTPUT_DIR) if f.startswith('mlp_phase1_epoch_') and f.endswith('.pt')]
    if checkpoint_files:
        print(f"[OK] 저장된 체크포인트 파일: {len(checkpoint_files)}개")
        for f in sorted(checkpoint_files):
            file_path = os.path.join(cfg.OUTPUT_DIR, f)
            size_mb = os.path.getsize(file_path) / (1024 * 1024)
            print(f"  - {f} ({size_mb:.2f} MB)")
    else:
        print(f"[WARN]  경고: 체크포인트 파일이 없습니다")
    
    # 3. 샘플 이미지 파일 확인
    sample_files = [f for f in os.listdir(cfg.SAMPLE_DIR) if f.endswith('.png')]
    if sample_files:
        print(f"[OK] 생성된 샘플 이미지: {len(sample_files)}개")
        for f in sorted(sample_files)[:5]:  # 최대 5개만 출력
            print(f"  - {f}")
        if len(sample_files) > 5:
            print(f"  ... 외 {len(sample_files) - 5}개")
    else:
        print(f"[WARN]  경고: 샘플 이미지 파일이 없습니다")
    
    # 4. 로그 파일 확인
    log_files = [f for f in os.listdir(cfg.LOG_DIR) if f.endswith('.json')]
    if log_files:
        print(f"[OK] 생성된 로그 파일: {len(log_files)}개")
        for f in log_files:
            print(f"  - {f}")
    
    # 5. 최종 검증 추론 테스트 (베스트 모델로)
    if os.path.exists(best_model_path):
        print(f"\n최종 검증: 베스트 모델로 추론 테스트...")
        try:
            # 베스트 모델 로드 (새로운 학습이면 모든 파라미터 포함)
            inheritance_mlp.load_state_dict(best_ckpt['model_state_dict'])
            inheritance_mlp.eval()
            
            # 검증 데이터에서 한 샘플 선택
            test_sample = None
            for father_img, mother_img, child_img in val_loader:
                if father_img is not None:
                    test_sample = (father_img[:1], mother_img[:1], child_img[:1])
                    break
            
            if test_sample:
                father_img, mother_img, child_img = test_sample
                father_img = father_img.to(cfg.DEVICE)
                mother_img = mother_img.to(cfg.DEVICE)
                
                with torch.no_grad():
                    _, w_father = e4e_encoder(father_img, randomize_noise=False, return_latents=True)
                    _, w_mother = e4e_encoder(mother_img, randomize_noise=False, return_latents=True)
                    w_child_pred = inheritance_mlp(w_father, w_mother)
                    # StyleGAN2 synthesis는 FP32를 요구하므로 Mixed Precision 비활성화
                    with torch.cuda.amp.autocast(enabled=False):
                        # stylegan2-ada synthesis는 텐서를 직접 받음
                        pred_img = stylegan_generator.synthesis(w_child_pred, noise_mode='const')
                    
                print(f"  [OK] 추론 테스트 성공: 이미지 생성 완료 ({pred_img.shape})")
            else:
                print(f"  [WARN]  경고: 테스트 샘플을 찾을 수 없습니다")
        except Exception as e:
            print(f"  [WARN]  경고: 추론 테스트 실패 - {e}")
    
    print("\n" + "="*60)
    print("📊 최종 결과 요약")
    print("="*60)
    print(f"체크포인트: {cfg.OUTPUT_DIR}")
    print(f"샘플 이미지: {cfg.SAMPLE_DIR}")
    print(f"로그: {cfg.LOG_DIR}")
    print("="*60)


if __name__ == '__main__':
    main()