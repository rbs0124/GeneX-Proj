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
from s_space import extract_s_code_from_ws, unflatten_s_code
from my_models_v2 import SplitFusionBlock, SplitSpec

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
        for name, module in self.G.synthesis.named_modules():
            if hasattr(module, 'affine') and module.affine is not None:
                if idx >= len(self.s_codes):
                    break
                
                # 1. 원본 Affine Layer 백업
                self.layers.append(module)
                self.original_affines.append(module.affine)
                
                # 2. 가짜 Affine Layer 생성 (입력 W를 무시하고 우리 S-code를 반환)
                s_val = self.s_codes[idx]
                
                class DummyAffine(nn.Module):
                    def __init__(self, s):
                        super().__init__()
                        self.s = s
                    def forward(self, x):
                        # x는 W벡터지만 무시하고, MLP가 만든 S벡터를 리턴
                        return self.s
                
                # 3. 바꿔치기 (Monkey Patching)
                module.affine = DummyAffine(s_val)
                idx += 1
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # 4. 원상복구 (다음 step을 위해 필수)
        for i, module in enumerate(self.layers):
            module.affine = self.original_affines[i]


class TrainA100Config:
    MAPPING_CSV = "./data/ff_database_map.csv"
    E4E_CKPT = "./pretrained_models/e4e_ffhq_encode.pt"
    STYLEGAN_CKPT = "./pretrained_models/ffhq.pkl"
    OUTPUT_DIR = "./checkpoints_v3_final"
    DEVICE = "cuda"

    # [A100 80GB 최적화 설정]
    BATCH_SIZE = 24
    ACCUM_STEPS = 1
    
    LR = 0.001
    EPOCHS = 50
    SAVE_INTERVAL = 5
    EARLY_STOP_PATIENCE = 20

    # [Loss 가중치 - 황금 비율]
    W_MSE = 1.0     # 기본 구조 유지
    W_COS = 1.0     # 벡터 방향성
    W_ID = 1.0      # 얼굴 식별 (가장 중요)
    W_LPIPS = 0.8   # 이미지 품질


def main():
    cfg = TrainA100Config()
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    scaler = GradScaler()

    print(f"============================================================")
    print(f"GeneX v3.0 Ultimate Training (A100 Edition)")
    print(f"Batch: {cfg.BATCH_SIZE} | ID Loss: {'ON' if HAS_EVAL_LIBS else 'OFF'}")
    print(f"============================================================")

    # 1. Dataset
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    dataset = FamilyDataset(mapping_file_path=cfg.MAPPING_CSV, transform=transform)
    # A100은 CPU worker를 넉넉히 씁니다.
    dataloader = DataLoader(dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=8, drop_last=True)

    # 2. Load Models
    print("[1/4] Loading Pretrained Models...")
    ckpt = torch.load(cfg.E4E_CKPT, map_location="cpu")
    opts = argparse.Namespace(**ckpt["opts"])
    opts.checkpoint_path = cfg.E4E_CKPT
    e4e = pSp(opts).to(cfg.DEVICE).eval()

    with open(cfg.STYLEGAN_CKPT, "rb") as f:
        G = legacy.load_network_pkl(f)["G_ema"].to(cfg.DEVICE).eval()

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
    split_spec = SplitSpec(
        coarse_layers=(0, 7),      # 0부터 6까지 (7개 레이어)
        medium_layers=(7, 15),     # 7부터 14까지 (8개 레이어)
        fine_layers=(15, 26)       # 15부터 25까지 (11개 레이어)
    )
    model = SplitFusionBlock(s_dims, split_spec).to(cfg.DEVICE).train()
    optimizer = optim.Adam(model.parameters(), lr=cfg.LR, weight_decay=1e-4)

    # 4. Training Loop
    print(f"[4/4] Start Training Loop ({cfg.EPOCHS} Epochs)...")

    for epoch in range(cfg.EPOCHS):
        optimizer.zero_grad()
        logs = {"mse": 0, "cos": 0, "id": 0, "lpips": 0}
        steps = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{cfg.EPOCHS}")
        for batch in pbar:
            # FamilyDataset은 튜플을 반환하므로 언패킹
            if isinstance(batch, tuple) and len(batch) == 3:
                img_f, img_m, img_c_real = batch
                img_f = img_f.to(cfg.DEVICE)
                img_m = img_m.to(cfg.DEVICE)
                img_c_real = img_c_real.to(cfg.DEVICE)
            elif isinstance(batch, dict):
                img_f = batch["father"].to(cfg.DEVICE)
                img_m = batch["mother"].to(cfg.DEVICE)
                img_c_real = batch["child"].to(cfg.DEVICE)
            else:
                continue  # None 값 건너뛰기

            with autocast():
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

                # (3) Image Generation (using SCodeInjector)
                pred_s_list = unflatten_s_code(pred_s_flat, s_dims)
                
                # 중요: Injector를 사용하여 Generator가 우리가 만든 S-code를 쓰도록 강제함
                with SCodeInjector(G, pred_s_list):
                    # ws에는 더미(w_f)를 넣어주어 shape check를 통과시킴
                    img_gen_1024 = G.synthesis(ws=w_f, noise_mode='const')
                
                img_gen_1024 = img_gen_1024.clamp(-1, 1)

                # Resize for Losses
                img_gen_256 = F.interpolate(img_gen_1024, size=(256, 256), mode='bilinear', align_corners=False)
                img_gen_160 = F.interpolate(img_gen_1024, size=(160, 160), mode='bilinear', align_corners=False)
                img_real_160 = F.interpolate(img_c_real, size=(160, 160), mode='bilinear', align_corners=False)

                # (4) Losses
                l_mse = F.mse_loss(pred_s_flat, s_c_target.flat)
                l_cos = 1.0 - F.cosine_similarity(pred_s_flat, s_c_target.flat, dim=1).mean()

                l_id = torch.tensor(0.0, device=cfg.DEVICE)
                l_lpips = torch.tensor(0.0, device=cfg.DEVICE)

                if HAS_EVAL_LIBS and facenet is not None and lpips_loss is not None:
                    # ID Loss (FaceNet) - 입력을 (0, 1) 범위로 변환
                    face_gen = (img_gen_160 + 1) / 2
                    face_real = (img_real_160 + 1) / 2
                    emb_gen = facenet(face_gen)
                    emb_real = facenet(face_real)
                    l_id = 1.0 - F.cosine_similarity(emb_gen, emb_real, dim=1).mean()
                    
                    # LPIPS Loss
                    l_lpips = lpips_loss(img_gen_256, img_c_real).mean()

                total_loss = (cfg.W_MSE * l_mse) + \
                             (cfg.W_COS * l_cos) + \
                             (cfg.W_ID * l_id) + \
                             (cfg.W_LPIPS * l_lpips)

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            logs["mse"] += l_mse.item()
            logs["cos"] += l_cos.item()
            logs["id"] += l_id.item()
            logs["lpips"] += l_lpips.item()
            steps += 1
            
            pbar.set_postfix({
                "ID": f"{l_id.item():.3f}",
                "LPIPS": f"{l_lpips.item():.3f}"
            })

        avg_mse = logs["mse"] / steps
        avg_cos = logs["cos"] / steps
        avg_id = logs["id"] / steps
        avg_lpips = logs["lpips"] / steps

        print(f"[Epoch {epoch+1:02d}] MSE={avg_mse:.4f} | Cos={avg_cos:.4f} | ID={avg_id:.4f} | LPIPS={avg_lpips:.4f}")

        if (epoch + 1) % cfg.SAVE_INTERVAL == 0:
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "split": asdict(split_spec),
                "s_dims": s_dims,
            }, os.path.join(cfg.OUTPUT_DIR, f"final_v3_epoch_{epoch+1:03d}.pt"))

    print("[Done] Ultimate Training Finished.")

if __name__ == "__main__":
    main()
