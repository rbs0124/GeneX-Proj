# train.py - Enhanced Version

import torch
import torch.nn as nn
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

# GPU 아키텍처 설정 (사용자 환경에 맞게 조정 가능)
os.environ['TORCH_CUDA_ARCH_LIST'] = '8.6'

sys.path.append('stylegan2')

# --- 직접 구현한 모듈 임포트 ---
from my_dataloader import FamilyDataset
from my_models import InheritanceMLP

# --- 클론한 외부 저장소 임포트 ---
from e4e.models.psp import pSp
from stylegan2 import legacy


# --- 하이퍼파라미터 및 경로 설정 ---
class Config:
    # 경로 설정
    DATASET_MAP_PATH = './data/ff_database_map.csv'
    E4E_CHECKPOINT_PATH = './pretrained_models/e4e_ffhq_encode.pt'
    STYLEGAN2_CHECKPOINT_PATH = './pretrained_models/ffhq.pkl'
    OUTPUT_DIR = './checkpoints'
    SAMPLE_DIR = './generated_samples'
    LOG_DIR = './logs'
    
    # 데이터 설정
    IMG_SIZE = 256
    BATCH_SIZE = 2
    VAL_SPLIT = 0.1  # 검증 데이터 비율
    NUM_WORKERS = 2
    
    # 디바이스 설정
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Phase 1 설정 (MLP만 학습)
    PHASE1_EPOCHS = 50
    PHASE1_LR = 1e-4
    PHASE1_SCHEDULER_PATIENCE = 5
    PHASE1_SCHEDULER_FACTOR = 0.5
    
    # Phase 2 설정 (전체 미세조정)
    PHASE2_EPOCHS = 100
    PHASE2_LR_MLP = 1e-5
    PHASE2_LR_ENCODER = 2e-7
    
    # 손실 가중치
    W_LATENT = 2.0      # W+ 공간 MSE 손실 (1.0 → 2.0 증가)
    W_LPIPS = 1.5       # LPIPS 지각 손실 (0.8 → 1.5 증가)
    W_KL = 0.1          # KL divergence (0.01 → 0.1 증가, 안개 현상 해결)
    W_IDENTITY = 0.5    # Identity 손실 (아직 구현 안 됨)
    
    # 학습 안정화
    GRAD_CLIP = 1.0     # Gradient clipping
    SEED = 42           # 재현성을 위한 시드
    
    # 검증 및 저장
    VAL_EVERY = 1       # N epoch마다 검증
    SAVE_EVERY = 5      # N epoch마다 체크포인트 저장
    SAMPLE_EVERY = 1    # N epoch마다 샘플 이미지 생성
    NUM_SAMPLES = 4     # 생성할 샘플 이미지 수
    
    # 조기 종료
    EARLY_STOP_PATIENCE = 15
    
    # MLP 설정
    MLP_HIDDEN_DIM = 512
    MLP_DROPOUT = 0.1
    MLP_USE_FILM = True
    MLP_USE_ATTENTION = True
    MLP_USE_PROBABILISTIC = True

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
    print("✓ e4e encoder loaded.")

    # StyleGAN2 생성기 로드
    with open(cfg.STYLEGAN2_CHECKPOINT_PATH, 'rb') as f:
        stylegan_generator = legacy.load_network_pkl(f)['G_ema'].to(cfg.DEVICE)
        stylegan_generator.eval()
    print("✓ StyleGAN2 generator loaded.")

    # 상속 네트워크(MLP) 인스턴스 생성 (개선된 버전)
    inheritance_mlp = InheritanceMLP(
        num_layers=18,
        latent_dim=512,
        hidden_dim=cfg.MLP_HIDDEN_DIM,
        use_film=cfg.MLP_USE_FILM,
        use_attention=cfg.MLP_USE_ATTENTION,
        use_probabilistic=cfg.MLP_USE_PROBABILISTIC,
        dropout=cfg.MLP_DROPOUT
    ).to(cfg.DEVICE)
    print("✓ Enhanced InheritanceMLP initialized.")

    # LPIPS 손실 함수 로드
    lpips_loss_fn = lpips.LPIPS(net='alex').to(cfg.DEVICE).eval()
    print("✓ LPIPS loss function loaded.")

    return e4e_encoder, stylegan_generator, inheritance_mlp, lpips_loss_fn


# ============================================
# 손실 함수 계산
# ============================================

def compute_kl_loss(mu, logvar):
    """
    KL divergence 손실 계산 (VAE 스타일)
    KL(q(z|x) || p(z)) where p(z) = N(0, I)
    """
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
    return kl_loss.mean()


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
        pred_img = stylegan_gen.synthesis(w_pred, noise_mode='const', force_fp32=True)
        real_img = stylegan_gen.synthesis(w_real, noise_mode='const', force_fp32=True)
        
        # 이미지 공간 코사인 유사도
        pred_img_flat = pred_img.view(pred_img.size(0), -1)
        real_img_flat = real_img.view(real_img.size(0), -1)
        img_cosine_sim = F.cosine_similarity(pred_img_flat, real_img_flat, dim=1).mean()
        metrics['img_cosine_sim'] = img_cosine_sim.item()
        
        # 이미지 공간 MSE
        img_mse = nn.functional.mse_loss(pred_img, real_img)
        metrics['img_mse'] = img_mse.item()
    
    return metrics


def compute_losses(cfg, w_pred, w_real, stylegan_gen, lpips_fn, use_probabilistic=False):
    """
    통합 손실 함수 계산
    
    Args:
        cfg: Config 객체
        w_pred: 예측된 W+ (또는 mu, logvar, sample 튜플)
        w_real: 실제 W+
        stylegan_gen: StyleGAN2 생성기
        lpips_fn: LPIPS 손실 함수
        use_probabilistic: 확률적 출력 사용 여부
    
    Returns:
        total_loss, loss_dict
    """
    loss_dict = {}
    
    # 확률적 출력인 경우
    if use_probabilistic and isinstance(w_pred, tuple):
        mu, logvar, w_pred_sample = w_pred
        
        # 1. Latent MSE Loss (평균 기준)
        latent_loss = nn.functional.mse_loss(mu, w_real)
        loss_dict['latent'] = latent_loss.item()
        
        # 2. KL Divergence Loss
        kl_loss = compute_kl_loss(mu, logvar)
        loss_dict['kl'] = kl_loss.item()
        
        # 이미지 생성은 샘플링된 값 사용
        w_for_image = w_pred_sample
    else:
        # 결정론적 출력
        latent_loss = nn.functional.mse_loss(w_pred, w_real)
        loss_dict['latent'] = latent_loss.item()
        kl_loss = 0
        w_for_image = w_pred
    
    # 3. LPIPS Loss (이미지 공간)
    with torch.no_grad():
        img_real = stylegan_gen.synthesis(w_real, noise_mode='const', force_fp32=True)
    img_pred = stylegan_gen.synthesis(w_for_image, noise_mode='const', force_fp32=True)
    
    lpips_loss = lpips_fn(img_pred, img_real).mean()
    loss_dict['lpips'] = lpips_loss.item()
    
    # 총 손실 계산
    total_loss = (cfg.W_LATENT * latent_loss + 
                  cfg.W_LPIPS * lpips_loss)
    
    if use_probabilistic and isinstance(w_pred, tuple):
        total_loss += cfg.W_KL * kl_loss
    
    loss_dict['total'] = total_loss.item()
    
    return total_loss, loss_dict


# ============================================
# 검증 함수
# ============================================

def validate(cfg, e4e_encoder, inheritance_mlp, stylegan_gen, lpips_fn, val_loader):
    """검증 데이터셋에 대한 평가"""
    inheritance_mlp.eval()
    total_losses = {'latent': 0, 'lpips': 0, 'kl': 0, 'total': 0}
    num_batches = 0
    
    with torch.no_grad():
        for father_img, mother_img, child_img in val_loader:
            if father_img is None:
                continue
            
            father_img = father_img.to(cfg.DEVICE)
            mother_img = mother_img.to(cfg.DEVICE)
            child_img = child_img.to(cfg.DEVICE)
            
            # W+ 인코딩
            _, w_father = e4e_encoder(father_img, randomize_noise=False, return_latents=True)
            _, w_mother = e4e_encoder(mother_img, randomize_noise=False, return_latents=True)
            _, w_child_real = e4e_encoder(child_img, randomize_noise=False, return_latents=True)
            
            # 예측 (확률적 출력인 경우 분포 정보 받기)
            if cfg.MLP_USE_PROBABILISTIC:
                mu, logvar, w_child_pred = inheritance_mlp(w_father, w_mother, return_distribution=True)
                w_pred = (mu, logvar, w_child_pred)
            else:
                w_pred = inheritance_mlp(w_father, w_mother)
            
            # 손실 계산
            _, loss_dict = compute_losses(cfg, w_pred, w_child_real, stylegan_gen, lpips_fn, cfg.MLP_USE_PROBABILISTIC)
            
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
    for father_img, mother_img, child_img in val_loader:
        if father_img is None:
            continue
        samples.append((father_img, mother_img, child_img))
        if len(samples) >= num_samples:
            break
    
    if not samples:
        print("경고: 샘플 생성을 위한 데이터가 없습니다.")
        return
    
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
            
            # 이미지 생성
            pred_img = stylegan_gen.synthesis(w_child_pred, noise_mode='const', force_fp32=True)
            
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
    print(f"✓ 샘플 이미지 저장: {save_path}")
    
    inheritance_mlp.train()


# ============================================
# Phase 1: MLP만 학습
# ============================================

def train_phase1(cfg, e4e_encoder, inheritance_mlp, stylegan_gen, lpips_fn, train_loader, val_loader):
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
        verbose=True
    )
    
    # 학습 기록
    best_val_loss = float('inf')
    patience_counter = 0
    train_history = []
    
    inheritance_mlp.train()
    
    for epoch in range(1, cfg.PHASE1_EPOCHS + 1):
        epoch_losses = {'latent': 0, 'lpips': 0, 'kl': 0, 'total': 0}
        num_batches = 0
        
        # 학습 루프
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.PHASE1_EPOCHS}")
        for father_img, mother_img, child_img in loop:
            if father_img is None:
                continue
            
            father_img = father_img.to(cfg.DEVICE)
            mother_img = mother_img.to(cfg.DEVICE)
            child_img = child_img.to(cfg.DEVICE)
            
            optimizer.zero_grad()
            
            # W+ 인코딩 (e4e는 고정)
            with torch.no_grad():
                _, w_father = e4e_encoder(father_img, randomize_noise=False, return_latents=True)
                _, w_mother = e4e_encoder(mother_img, randomize_noise=False, return_latents=True)
                _, w_child_real = e4e_encoder(child_img, randomize_noise=False, return_latents=True)
            
            # 자녀 W+ 예측
            if cfg.MLP_USE_PROBABILISTIC:
                mu, logvar, w_child_pred = inheritance_mlp(w_father, w_mother, return_distribution=True)
                w_pred = (mu, logvar, w_child_pred)
            else:
                w_pred = inheritance_mlp(w_father, w_mother)
            
            # 손실 계산
            loss, loss_dict = compute_losses(cfg, w_pred, w_child_real, stylegan_gen, lpips_fn, cfg.MLP_USE_PROBABILISTIC)
            
            # 역전파
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(inheritance_mlp.parameters(), cfg.GRAD_CLIP)
            
            optimizer.step()
            
            # 손실 누적
            for key in epoch_losses.keys():
                epoch_losses[key] += loss_dict.get(key, 0)
            num_batches += 1
            
            # 진행 상황 표시 (손실 정보 추가)
            if num_batches % 10 == 0:  # 10 배치마다 지표 표시
                loop.set_postfix({
                    'loss': f"{loss_dict['total']:.4f}",
                    'latent': f"{loss_dict.get('latent', 0):.4f}",
                    'lpips': f"{loss_dict.get('lpips', 0):.4f}",
                    'kl': f"{loss_dict.get('kl', 0):.4f}"
                })
        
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
        print(f"   - KL Loss: {avg_train_loss.get('kl', 0):.6f}")
        
        # 검증
        if epoch % cfg.VAL_EVERY == 0:
            print(f"\n[Epoch {epoch}] 검증 중...")
            avg_val_loss = validate(cfg, e4e_encoder, inheritance_mlp, stylegan_gen, lpips_fn, val_loader)
            
            print(f"Train Loss: {avg_train_loss['total']:.4f} | Val Loss: {avg_val_loss['total']:.4f}")
            print(f"  - Latent: {avg_val_loss['latent']:.4f} | LPIPS: {avg_val_loss['lpips']:.4f}")
            if cfg.MLP_USE_PROBABILISTIC:
                print(f"  - KL: {avg_val_loss['kl']:.4f}")
            
            # 학습률 스케줄러
            scheduler.step(avg_val_loss['total'])
            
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
                print(f"✓ 베스트 모델 저장: {save_path}")
            else:
                patience_counter += 1
            
            # 기록 저장
            train_history.append({
                'epoch': epoch,
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss
            })
        
        # 주기적 체크포인트 저장
        if epoch % cfg.SAVE_EVERY == 0:
            save_path = os.path.join(cfg.OUTPUT_DIR, f'mlp_phase1_epoch_{epoch}.pt')
            torch.save(inheritance_mlp.state_dict(), save_path)
            print(f"✓ 체크포인트 저장: {save_path}")
        
        # 샘플 이미지 생성
        if epoch % cfg.SAMPLE_EVERY == 0:
            generate_samples(cfg, e4e_encoder, inheritance_mlp, stylegan_gen, val_loader, epoch, cfg.NUM_SAMPLES)
        
        # 조기 종료
        if patience_counter >= cfg.EARLY_STOP_PATIENCE:
            print(f"\n조기 종료: {cfg.EARLY_STOP_PATIENCE} epoch 동안 개선 없음")
            break
    
    # 학습 기록 저장
    history_path = os.path.join(cfg.LOG_DIR, 'phase1_history.json')
    with open(history_path, 'w') as f:
        json.dump(train_history, f, indent=2)
    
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
    print(f"✓ Config saved to {config_save_path}")
    
    # 디바이스 확인
    print(f"\n사용 디바이스: {cfg.DEVICE}")
    if cfg.DEVICE.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    # 1. 모델 로드
    print("\n" + "="*60)
    print("모델 로딩 중...")
    print("="*60)
    e4e_encoder, stylegan_generator, inheritance_mlp, lpips_loss_fn = load_models(cfg)
    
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
    
    # 3. Phase 1 학습 실행
    train_phase1(
        cfg, 
        e4e_encoder, 
        inheritance_mlp, 
        stylegan_generator, 
        lpips_loss_fn, 
        train_loader, 
        val_loader
    )
    
    # 4. Phase 2는 추후 구현
    # 베스트 모델 로드 후 Phase 2 실행
    # best_ckpt = torch.load(os.path.join(cfg.OUTPUT_DIR, 'best_mlp_phase1.pt'))
    # inheritance_mlp.load_state_dict(best_ckpt['model_state_dict'])
    # train_phase2(cfg, e4e_encoder, stylegan_generator, inheritance_mlp, lpips_loss_fn, train_loader, val_loader)
    
    print("\n" + "="*60)
    print("🎉 전체 학습 완료!")
    print("="*60)
    print(f"체크포인트: {cfg.OUTPUT_DIR}")
    print(f"샘플 이미지: {cfg.SAMPLE_DIR}")
    print(f"로그: {cfg.LOG_DIR}")


if __name__ == '__main__':
    main()