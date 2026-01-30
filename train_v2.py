"""
train_v2.py
===========
GeneX v3.0 Ultimate Training Script
- Optimized for A100 80GB (Batch Size 24)
- Fixes: 'styles' argument error in G.synthesis (via SCodeInjector)
- Features: ID Loss (FaceNet) + LPIPS Loss + Cosine Similarity
"""

import os
import sys
import argparse
from dataclasses import asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
# PyTorch 버전 호환성: torch.amp (2.0+) 또는 torch.cuda.amp (1.x)
try:
    from torch.amp import autocast, GradScaler
except ImportError:
    # 하위 호환성: PyTorch 1.x
    from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

# 외부 라이브러리 (평가용)
try:
    from facenet_pytorch import InceptionResnetV1
    import lpips
    HAS_EVAL_LIBS = True
except ImportError:
    print("⚠️  Warning: facenet-pytorch 또는 lpips가 설치되지 않았습니다.")
    HAS_EVAL_LIBS = False

sys.path.append("stylegan2")

from my_dataloader import FamilyDataset
from e4e.models.psp import pSp
from stylegan2 import legacy
from stylegan2.training.networks import Generator  # 우리가 수정한 로컬 networks.py의 클래스
from s_space import extract_s_code_from_ws, unflatten_s_code
from my_models_v2 import SplitFusionBlock, SplitSpec


# ==========================================
# [NEW] Latent Discriminator (S-code 판별자)
# ==========================================
class LatentDiscriminator(nn.Module):
    """
    S-code 판별자:
    MLP가 만든 S-code(Fake)와 실제 S-code(Real)의 분포 차이를 감지합니다.
    """
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),  # 과적합 방지
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 1)  # 출력: 1(Real) ~ 0(Fake)
        )

    def forward(self, x):
        return self.net(x)


def group_s_code_by_blocks(G, s_code_per_layer):
    """
    per_layer S-code 리스트를 SynthesisNetwork가 기대하는 블록별 그룹으로 변환.
    extract_s_code_from_ws가 반환하는 per_layer는 이미 블록 순서대로 정렬되어 있으므로,
    그대로 사용하면 됩니다.
    """
    return s_code_per_layer

# ==========================================
# [핵심] S-Code 강제 주입기 (Style Injection)
# ==========================================
class SCodeInjector:
    """
    StyleGAN2 Generator의 Affine Layer를 일시적으로 교체하여
    우리가 예측한 S-code(MLP 출력)를 강제로 사용하여 이미지를 생성하게 합니다.
    """
    def __init__(self, G, s_codes):
        self.G = G
        self.s_codes = s_codes
        self.original_affines = []
        self.layers = []

    def __enter__(self):
        # G.synthesis 내부의 모든 레이어를 탐색하여 affine 변환을 찾습니다.
        idx = 0
        # s_codes는 unflatten_s_code()로 풀린 리스트여야 합니다.
        affine_modules = []
        for name, module in self.G.synthesis.named_modules():
            if hasattr(module, 'affine') and module.affine is not None:
                affine_modules.append((name, module))
        
        # 레이어 개수 검증
        if len(affine_modules) != len(self.s_codes):
            raise ValueError(
                f"SCodeInjector: 레이어 개수 불일치! "
                f"예상: {len(self.s_codes)}개, 실제: {len(affine_modules)}개"
            )
        
        # s_codes는 unflatten_s_code()로 풀린 리스트여야 합니다.
        for name, module in affine_modules:
            # 1. 원본 Affine Layer 백업
            self.layers.append(module)
            self.original_affines.append(module.affine)
            
            # 2. 가짜 Affine Layer 생성 (입력 W를 무시하고 우리 S-code를 반환)
            s_val = self.s_codes[idx]
            
            class DummyAffine(nn.Module):
                def __init__(self, s):
                    super().__init__()
                    # s는 [B, dim] 형태의 텐서
                    if not isinstance(s, torch.Tensor):
                        raise TypeError(f"DummyAffine: s must be a Tensor, got {type(s)}")
                    self.register_buffer('s', s)
                
                def forward(self, x):
                    # x: [B, w_dim] 형태의 W 벡터
                    # s: [B, dim] 형태의 S 벡터
                    # 배치 크기가 다를 수 있으므로 브로드캐스팅 처리
                    if self.s.shape[0] != x.shape[0]:
                        # 배치 크기가 다르면 첫 번째 배치의 s를 복제
                        batch_size = x.shape[0]
                        if self.s.shape[0] == 1:
                            s_broadcast = self.s.repeat(batch_size, 1)
                        else:
                            # 배치 크기가 맞지 않으면 첫 번째 샘플 사용
                            s_broadcast = self.s[:1].repeat(batch_size, 1)
                        return s_broadcast
                    return self.s
            
            # 3. 바꿔치기 (Monkey Patching)
            module.affine = DummyAffine(s_val)
            idx += 1
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # 4. 원상복구 (예외 발생 시에도 반드시 복구)
        try:
            for i, module in enumerate(self.layers):
                if i < len(self.original_affines):
                    module.affine = self.original_affines[i]
        except Exception as e:
            print(f"⚠️  Warning: SCodeInjector 복구 중 오류 발생: {e}")


class TrainA100Config:
    MAPPING_CSV = "./data/ff_database_map.csv"
    E4E_CKPT = "./pretrained_models/e4e_ffhq_encode.pt"
    STYLEGAN_CKPT = "./pretrained_models/ffhq.pkl"
    OUTPUT_DIR = "./checkpoints_v3_final"
    
    # 기본값 (main()에서 환경에 맞게 자동 조정됨)
    BATCH_SIZE = 4
    NUM_WORKERS = 2
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    ACCUM_STEPS = 1
    LR = 0.0001
    EPOCHS = 50  # 메인 학습 모드: 50 에포크
    SAVE_INTERVAL = 2
    EARLY_STOP_PATIENCE = 20

    # [Loss 가중치 - 황금 비율]
    W_MSE = 1.0     # 기본 구조 유지
    W_COS = 1.0     # 벡터 방향성
    W_ID = 0.8      # 얼굴 식별 (가장 중요)
    W_LPIPS = 0.8   # 이미지 품질


def main():
    cfg = TrainA100Config()
    
    # 환경 자동 감지 및 설정 조정
    IS_COLAB = os.path.exists('/content') or 'COLAB_GPU' in os.environ
    cfg.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # GPU 메모리에 따른 배치 사이즈 자동 조정
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        
        if IS_COLAB:
            # Colab: A100 80GB 기준
            cfg.BATCH_SIZE = 24
            cfg.NUM_WORKERS = 8
        elif gpu_memory_gb >= 24:
            # 로컬 고사양 GPU (RTX 3090, 4090 등)
            cfg.BATCH_SIZE = 8
            cfg.NUM_WORKERS = 4
        elif gpu_memory_gb >= 12:
            # 중급 GPU (RTX 3060, 3070 등)
            cfg.BATCH_SIZE = 4
            cfg.NUM_WORKERS = 2
        else:
            # 저사양 GPU (8GB 이하)
            cfg.BATCH_SIZE = 2
            cfg.NUM_WORKERS = 0  # Windows에서는 0 권장
    else:
        # CPU만 사용 가능
        gpu_name = "CPU"
        gpu_memory_gb = 0
        cfg.BATCH_SIZE = 1
        cfg.NUM_WORKERS = 0
    
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    # PyTorch 버전 호환성: torch.amp.GradScaler('cuda') 또는 torch.cuda.amp.GradScaler()
    # import된 모듈 경로로 판단
    if 'torch.amp' in str(GradScaler.__module__):
        # torch.amp.GradScaler (PyTorch 2.0+) - device 인자 필요
        scaler = GradScaler('cuda') if torch.cuda.is_available() else GradScaler('cpu')
    else:
        # torch.cuda.amp.GradScaler (PyTorch 1.x) - 인자 없이 호출
        scaler = GradScaler()

    # 환경 정보 출력
    env_type = "Colab" if IS_COLAB else "로컬"
    
    print(f"============================================================")
    print(f"GeneX v3.0 Ultimate Training")
    print(f"환경: {env_type} | GPU: {gpu_name} ({gpu_memory_gb:.1f}GB)")
    print(f"Batch: {cfg.BATCH_SIZE} | Workers: {cfg.NUM_WORKERS} | ID Loss: {'ON' if HAS_EVAL_LIBS else 'OFF'}")
    print(f"============================================================")

    # 1. Dataset
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    dataset = FamilyDataset(mapping_file_path=cfg.MAPPING_CSV, transform=transform)
    print(f"[INFO] 전체 데이터셋 사용: {len(dataset)}개 샘플")
    
    # 환경에 맞게 num_workers 자동 조정
    dataloader = DataLoader(
        dataset, 
        batch_size=cfg.BATCH_SIZE, 
        shuffle=True, 
        num_workers=cfg.NUM_WORKERS, 
        drop_last=True,
        pin_memory=True if torch.cuda.is_available() else False
    )

    # 2. Load Models
    print("[1/4] Loading Pretrained Models...")
    ckpt = torch.load(cfg.E4E_CKPT, map_location="cpu")
    opts = argparse.Namespace(**ckpt["opts"])
    opts.checkpoint_path = cfg.E4E_CKPT
    e4e = pSp(opts).to(cfg.DEVICE).eval()

    # StyleGAN2 Generator 로드 (뇌 이식 방법)
    print(" - Loading StyleGAN2 generator...")
    with open(cfg.STYLEGAN_CKPT, "rb") as f:
        # 1. pickle에서 원본 모델 로드 (가중치 추출용)
        old_G = legacy.load_network_pkl(f)["G_ema"].to(cfg.DEVICE)
    
    # 2. 우리가 수정한 networks.py의 Generator로 새 모델 생성
    print(" - Constructing new Generator from local networks.py...")
    new_G = Generator(
        z_dim=old_G.z_dim,
        c_dim=old_G.c_dim,
        w_dim=old_G.w_dim,
        img_resolution=old_G.img_resolution,
        img_channels=old_G.img_channels,
    ).to(cfg.DEVICE).eval()
    
    # 3. 가중치 이식 (State Dict Copy)
    new_G.load_state_dict(old_G.state_dict())
    print(" - [Success] Weights transferred to the modified Generator!")
    
    # old_G는 이제 필요 없으므로 삭제 (메모리 절약)
    del old_G
    G = new_G

    # Loss Models
    facenet, lpips_loss = None, None
    if HAS_EVAL_LIBS:
        print("[2/4] Loading Loss Models (FaceNet, LPIPS)...")
        facenet = InceptionResnetV1(pretrained='vggface2').to(cfg.DEVICE).eval()
        lpips_loss = lpips.LPIPS(net='alex').to(cfg.DEVICE).eval()
        for p in facenet.parameters(): p.requires_grad = False
        for p in lpips_loss.parameters(): p.requires_grad = False

    # Freeze Pretrained
    for p in e4e.parameters(): p.requires_grad = False
    for p in G.parameters(): p.requires_grad = False

    # 3. Setup Fusion Model
    print("[3/4] Initializing Fusion MLP...")
    # Dummy run to get dims
    dummy_ws = torch.randn(1, 18, 512).to(cfg.DEVICE)
    with torch.no_grad():
        dummy_s = extract_s_code_from_ws(G, dummy_ws)

    s_dims = dummy_s.dims
    num_layers = len(s_dims)
    
    # s_dims 길이에 맞춰 split_spec 조정
    if num_layers < 26:
        print(f"⚠️  Warning: s_dims 길이가 {num_layers}개입니다. split_spec을 조정합니다.")
        # 동적으로 분할 (대략 1/3씩)
        coarse_end = min(7, num_layers // 3)
        medium_end = min(15, num_layers * 2 // 3)
        split_spec = SplitSpec(
            coarse_layers=(0, coarse_end),
            medium_layers=(coarse_end, medium_end),
            fine_layers=(medium_end, num_layers)
        )
    else:
        split_spec = SplitSpec(
            coarse_layers=(0, 7),      # 0부터 6까지 (7개 레이어)
            medium_layers=(7, 15),     # 7부터 14까지 (8개 레이어)
            fine_layers=(15, num_layers)  # 15부터 끝까지
        )
    
    print(f"[Info] s_dims: {num_layers} layers, split: coarse={split_spec.coarse_layers}, "
          f"medium={split_spec.medium_layers}, fine={split_spec.fine_layers}")
    model = SplitFusionBlock(s_dims, split_spec).to(cfg.DEVICE).train()
    optimizer = optim.Adam(model.parameters(), lr=cfg.LR, weight_decay=1e-4)

    # ============================================================
    # 🔥 [추가] Best 모델 불러오기 (Fine-Tuning)
    # ============================================================
    best_ckpt_path = os.path.join(cfg.OUTPUT_DIR, "split_fusion_best.pt")
    if os.path.exists(best_ckpt_path):
        print(f"🔄 [Resume] 베스트 모델 로드 중: {best_ckpt_path}")
        ckpt = torch.load(best_ckpt_path, map_location=cfg.DEVICE)
        model.load_state_dict(ckpt['model_state_dict'])
        # (선택) optimizer도 로드하고 싶으면 아래 주석 해제
        # optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        print("✅ 모델 로드 완료! 여기서부터 추가 학습을 시작합니다.")
    else:
        print("⚠️ 베스트 모델이 없어 처음부터 시작합니다.")
    # ============================================================

    # ============================================================
    # 🔥 [NEW] 판별자(Discriminator) 초기화 (Adversarial Training)
    # ============================================================
    print("[3.5/4] Initializing Discriminator for Adversarial Training...")
    
    # S-code의 전체 차원 수 계산
    total_s_dim = sum(s_dims)
    
    # 판별자 생성
    discriminator = LatentDiscriminator(total_s_dim).to(cfg.DEVICE).train()
    
    # 판별자용 옵티마이저 (Generator보다 학습률을 절반으로 낮춤)
    opt_D = optim.Adam(discriminator.parameters(), lr=cfg.LR * 0.5, betas=(0.5, 0.999))
    
    # GAN Loss 함수 (BCEWithLogitsLoss 추천)
    criterion_gan = nn.BCEWithLogitsLoss()
    
    # [중요] GAN Loss 가중치 (0.05 ~ 0.1 추천)
    # 너무 크면 이미지가 깨지고, 너무 작으면 효과가 없음
    W_GAN = 0.01
    
    # [중요] Stddev Loss 가중치 (5.0 추천)
    # S-code의 분산을 유지하여 흐릿함 방지
    W_STD = 1.0
    
    print(f" - Discriminator Ready. (Input Dim: {total_s_dim}, GAN Weight: {W_GAN}, Std Weight: {W_STD})")
    # ============================================================

    # 4. Training Loop
    print(f"[4/4] Start Training Loop ({cfg.EPOCHS} Epochs)...")
    
    # Early Stopping 변수
    best_loss = float('inf')
    patience_counter = 0

    for epoch in range(cfg.EPOCHS):
        optimizer.zero_grad()
        opt_D.zero_grad()  # Discriminator 옵티마이저도 초기화
        logs = {"mse": 0, "cos": 0, "id": 0, "lpips": 0, "gan": 0, "d_loss": 0, "std": 0}
        steps = 0

        total_batches = len(dataloader)
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{cfg.EPOCHS}", 
                    total=total_batches, unit="batch", 
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
        for batch in pbar:
            # FamilyDataset 반환값 언패킹 (수정된 부분)
            try:
                # [FIX] list와 tuple 모두 허용 (PyTorch DataLoader는 보통 list를 반환함)
                if isinstance(batch, (tuple, list)) and len(batch) == 3:
                    img_f, img_m, img_c_real = batch
                elif isinstance(batch, dict):
                    img_f = batch.get("father")
                    img_m = batch.get("mother")
                    img_c_real = batch.get("child")
                else:
                    # 디버깅을 위해 건너뛰는 이유 출력 (필요시 주석 해제)
                    # print(f"⚠️ Warning: 알 수 없는 배치 형식입니다: {type(batch)}")
                    continue

                # None 값 체크
                if img_f is None or img_m is None or img_c_real is None:
                    continue
                
                img_f = img_f.to(cfg.DEVICE)
                img_m = img_m.to(cfg.DEVICE)
                img_c_real = img_c_real.to(cfg.DEVICE)
                
            except (AttributeError, TypeError, KeyError) as e:
                print(f"⚠️  Warning: 배치 로드 실패, 건너뜀: {e}")
                continue

            # PyTorch 버전 호환성: autocast('cuda') 또는 autocast()
            # torch.amp.autocast('cuda')는 PyTorch 2.0+, torch.cuda.amp.autocast()는 인자 없음
            # import된 모듈 경로로 판단
            if 'torch.amp' in str(autocast.__module__):
                # torch.amp.autocast (PyTorch 2.0+) - device 인자 필요
                autocast_ctx = autocast('cuda' if torch.cuda.is_available() else 'cpu')
            else:
                # torch.cuda.amp.autocast (PyTorch 1.x) - 인자 없음
                autocast_ctx = autocast()
            
            with autocast_ctx:
                # (1) Extract S-codes
                with torch.no_grad():
                    _, w_f = e4e(img_f, randomize_noise=False, return_latents=True)
                    _, w_m = e4e(img_m, randomize_noise=False, return_latents=True)
                    _, w_c = e4e(img_c_real, randomize_noise=False, return_latents=True)

                    s_f = extract_s_code_from_ws(G, w_f)
                    s_m = extract_s_code_from_ws(G, w_m)
                    s_c_target = extract_s_code_from_ws(G, w_c)

                # (2) Forward MLP
                pred_s_flat = model(s_f.flat, s_m.flat)
                
                # 차원 검증
                expected_dim = sum(s_dims)
                if pred_s_flat.shape[1] != expected_dim:
                    raise ValueError(
                        f"unflatten_s_code 차원 불일치! "
                        f"예상: {expected_dim}, 실제: {pred_s_flat.shape[1]}"
                    )

                # ============================================================
                # 🔥 [NEW] Adversarial Training (GAN Logic)
                # ============================================================
                
                # --- A. 판별자(D) 학습 ---
                # Real 데이터: 실제 자녀 이미지에서 추출한 S-code
                real_s = s_c_target.flat.detach()
                # Fake 데이터: MLP가 예측한 S-code (detach로 G로 가는 그래디언트 차단)
                fake_s_detached = pred_s_flat.detach()

                # 1. Real 판별
                d_real_logits = discriminator(real_s)
                loss_d_real = criterion_gan(d_real_logits, torch.ones_like(d_real_logits))
                
                # 2. Fake 판별
                d_fake_logits = discriminator(fake_s_detached)
                loss_d_fake = criterion_gan(d_fake_logits, torch.zeros_like(d_fake_logits))
                
                # 3. D Loss 계산
                loss_d = (loss_d_real + loss_d_fake) * 0.5
                
                # --- B. 생성자(G) 학습용 Adversarial Loss 계산 ---
                # 판별자를 속이는 방향으로 학습 (Target = 1)
                # 이번에는 detach하지 않은 pred_s_flat을 넣어서 그래디언트가 MLP로 흐르게 함
                d_fake_logits_for_g = discriminator(pred_s_flat)
                loss_g_adv = criterion_gan(d_fake_logits_for_g, torch.ones_like(d_fake_logits_for_g))
                # ============================================================

                # (3) Image Generation (S-space 직접 주입 방식)
                # inference_v2.py와 동일한 방식 사용 (SCodeInjector 대신)
                pred_s_list = unflatten_s_code(pred_s_flat, s_dims)
                pred_s_grouped = group_s_code_by_blocks(G, pred_s_list)
            
            # G.synthesis는 autocast() 밖에서 호출 (dtype 검증 충돌 방지)
            # Mixed Precision은 MLP 학습에만 사용하고, 이미지 생성은 float32로
            # 🔥 [수정] noise_mode를 'random'으로 변경하여 텍스처 학습 유도
            # 학습 중 다양한 노이즈를 경험하게 하여 피부 질감(모공, 잡티)을 학습
            try:
                img_gen_1024 = G.synthesis(ws=None, styles=pred_s_grouped, noise_mode='random', force_fp32=True)
            except (ValueError, AssertionError) as e:
                print(f"⚠️  Warning: G.synthesis 오류, 이 배치 건너뜀: {e}")
                import traceback
                traceback.print_exc()
                continue
            
            # PyTorch 버전 호환성: autocast('cuda') 또는 autocast()
            # torch.amp.autocast('cuda')는 PyTorch 2.0+, torch.cuda.amp.autocast()는 인자 없음
            # import된 모듈 경로로 판단
            if 'torch.amp' in str(autocast.__module__):
                # torch.amp.autocast (PyTorch 2.0+) - device 인자 필요
                autocast_ctx = autocast('cuda' if torch.cuda.is_available() else 'cpu')
            else:
                # torch.cuda.amp.autocast (PyTorch 1.x) - 인자 없음
                autocast_ctx = autocast()
            
            with autocast_ctx:
                img_gen_1024 = img_gen_1024.clamp(-1, 1)

                # Resize for Losses
                img_gen_256 = F.interpolate(img_gen_1024, size=(256, 256), mode='bilinear', align_corners=False)
                img_gen_160 = F.interpolate(img_gen_1024, size=(160, 160), mode='bilinear', align_corners=False)
                
                # img_c_real 크기 확인 및 조정
                if img_c_real.shape[2:] != (256, 256):
                    img_c_real_256 = F.interpolate(img_c_real, size=(256, 256), mode='bilinear', align_corners=False)
                else:
                    img_c_real_256 = img_c_real
                
                img_real_160 = F.interpolate(img_c_real, size=(160, 160), mode='bilinear', align_corners=False)

                # (4) Losses
                l_mse = F.mse_loss(pred_s_flat, s_c_target.flat)
                l_cos = 1.0 - F.cosine_similarity(pred_s_flat, s_c_target.flat, dim=1).mean()
                
                # 🔥 [추가] Stddev Loss: S-code가 쪼그라드는 것 방지
                # 예측된 S-code의 표준편차가 타겟(실제 자녀)과 비슷해지도록 강제
                # 각 샘플별로 표준편차를 계산하여 L1 Loss로 비교
                l_std = F.l1_loss(pred_s_flat.std(dim=1), s_c_target.flat.std(dim=1))

                l_id = torch.tensor(0.0, device=cfg.DEVICE)
                l_lpips = torch.tensor(0.0, device=cfg.DEVICE)

                if HAS_EVAL_LIBS and facenet is not None and lpips_loss is not None:
                    try:
                        # ID Loss (FaceNet) - 입력을 (0, 1) 범위로 변환하고 정규화
                        face_gen = (img_gen_160 + 1) / 2
                        face_real = (img_real_160 + 1) / 2
                        # FaceNet은 [0, 1] 범위의 이미지를 기대하며, 필요시 정규화
                        # facenet_pytorch는 자동으로 정규화하므로 추가 처리 불필요
                        emb_gen = facenet(face_gen)
                        emb_real = facenet(face_real)
                        l_id = 1.0 - F.cosine_similarity(emb_gen, emb_real, dim=1).mean()
                    except Exception as e:
                        print(f"⚠️  Warning: FaceNet ID Loss 계산 실패: {e}")
                        l_id = torch.tensor(0.0, device=cfg.DEVICE)
                    
                    try:
                        # LPIPS Loss - 차원 확인
                        if img_gen_256.shape != img_c_real_256.shape:
                            # 차원이 다르면 리사이즈
                            img_c_real_256 = F.interpolate(
                                img_c_real, 
                                size=img_gen_256.shape[2:], 
                                mode='bilinear', 
                                align_corners=False
                            )
                        l_lpips = lpips_loss(img_gen_256, img_c_real_256).mean()
                    except Exception as e:
                        print(f"⚠️  Warning: LPIPS Loss 계산 실패: {e}")
                        l_lpips = torch.tensor(0.0, device=cfg.DEVICE)

                # [NEW] Total Loss에 GAN Loss + Stddev Loss 추가
                total_loss = (cfg.W_MSE * l_mse) + \
                             (cfg.W_COS * l_cos) + \
                             (cfg.W_ID * l_id) + \
                             (cfg.W_LPIPS * l_lpips) + \
                             (W_GAN * loss_g_adv) + \
                             (W_STD * l_std)  # <--- 🔥 Stddev Loss 추가!
                
                # NaN Loss 체크
                if torch.isnan(total_loss) or torch.isinf(total_loss):
                    print(f"⚠️  Warning: NaN/Inf Loss 감지, 이 배치 건너뜀")
                    continue

            # Backward pass
            # 1. Discriminator 학습 (먼저)
            scaler.scale(loss_d).backward()
            scaler.step(opt_D)
            scaler.update()
            opt_D.zero_grad()
            
            # 2. Generator (Fusion MLP) 학습
            scaler.scale(total_loss).backward()
            
            # Gradient clipping (overflow 방지)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            logs["mse"] += l_mse.item()
            logs["cos"] += l_cos.item()
            logs["id"] += l_id.item()
            logs["lpips"] += l_lpips.item()
            logs["gan"] += loss_g_adv.item()
            logs["d_loss"] += loss_d.item()
            logs["std"] += l_std.item()
            steps += 1
            
            # 진행 상황 업데이트 (더 자세한 정보)
            pbar.set_postfix({
                "Loss": f"{total_loss.item():.4f}",
                "MSE": f"{l_mse.item():.4f}",
                "ID": f"{l_id.item():.3f}",
                "LPIPS": f"{l_lpips.item():.3f}",
                "GAN": f"{loss_g_adv.item():.4f}",  # 화면에 GAN Loss 표시
                "STD": f"{l_std.item():.4f}",       # 화면에 Stddev Loss 표시
                "D_Loss": f"{loss_d.item():.4f}"    # 화면에 D Loss 표시
            })

        # Division by Zero 방지
        if steps == 0:
            print(f"[Epoch {epoch+1:02d}] ⚠️  Warning: 유효한 배치가 없어 이 epoch를 건너뜁니다.")
            continue
        
        avg_mse = logs["mse"] / steps
        avg_cos = logs["cos"] / steps
        avg_id = logs["id"] / steps
        avg_lpips = logs["lpips"] / steps
        avg_gan = logs["gan"] / steps
        avg_d_loss = logs["d_loss"] / steps
        avg_std = logs["std"] / steps

        avg_total = avg_mse + avg_cos + avg_id + avg_lpips + (W_GAN * avg_gan) + (W_STD * avg_std)
        print(f"[Epoch {epoch+1:02d}] Total={avg_total:.4f} | MSE={avg_mse:.4f} | Cos={avg_cos:.4f} | ID={avg_id:.4f} | LPIPS={avg_lpips:.4f} | GAN={avg_gan:.4f} | STD={avg_std:.4f} | D_Loss={avg_d_loss:.4f}")

        # Early Stopping 체크
        if avg_total < best_loss:
            best_loss = avg_total
            patience_counter = 0
            # 베스트 모델 저장
            best_path = os.path.join(cfg.OUTPUT_DIR, "split_fusion_best.pt")
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "split": asdict(split_spec),
                "s_dims": s_dims,
                "best_loss": best_loss,
            }, best_path)
            print(f"  --> [BEST] 모델 저장: {best_path}")
        else:
            patience_counter += 1
            if patience_counter >= cfg.EARLY_STOP_PATIENCE:
                print(f"\n{'='*60}")
                print(f"조기 종료: {cfg.EARLY_STOP_PATIENCE} epoch 동안 개선 없음")
                print(f"베스트 Loss: {best_loss:.6f}")
                print(f"{'='*60}")
                break

        # 주기적 체크포인트 저장
        if (epoch + 1) % cfg.SAVE_INTERVAL == 0:
            try:
                ckpt_path = os.path.join(cfg.OUTPUT_DIR, f"final_v3_epoch_{epoch+1:03d}.pt")
                torch.save({
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "split": asdict(split_spec),
                    "s_dims": s_dims,
                    "best_loss": best_loss,
                }, ckpt_path)
                print(f"  --> 체크포인트 저장: {ckpt_path}")
            except Exception as e:
                print(f"⚠️  Warning: 체크포인트 저장 실패: {e}")

    print("[Done] Ultimate Training Finished.")

if __name__ == "__main__":
    main()
