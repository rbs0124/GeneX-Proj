"""
train_v2.py
===========
GeneX v3.0 A100 80GB 최적화 학습 스크립트

목표:
- e4e로 (father, mother, child_real) 이미지를 ws(W+)로 인코딩
- StyleGAN2-ADA Generator의 affine(modulation) 출력으로부터 S-code를 추출 (ws -> S)
- 3-Split Fusion MLP가 (S_father, S_mother) -> S_child_real 을 회귀하도록 학습
- 실제 이미지 생성하여 ID Loss (FaceNet)와 LPIPS Loss 추가

A100 최적화 기능:
- Mixed Precision Training (AMP)로 속도 향상
- 큰 배치 사이즈 (8~16)로 안정적 학습
- Gradient Accumulation 제거 (메모리 충분)
- 실제 이미지 품질 평가 (ID Loss, LPIPS Loss)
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
    print("   ID Loss와 LPIPS Loss를 사용하려면: pip install facenet-pytorch lpips")
    HAS_EVAL_LIBS = False

sys.path.append("stylegan2")

from my_dataloader import FamilyDataset
from e4e.models.psp import pSp
from stylegan2 import legacy

from s_space import extract_s_code_from_ws, unflatten_s_code
from my_models_v2 import SplitFusionBlock, SplitSpec


class TrainV2Config:
    # paths
    MAPPING_CSV = "./data/ff_database_map.csv"
    E4E_CKPT = "./pretrained_models/e4e_ffhq_encode.pt"
    STYLEGAN_PKL = "./pretrained_models/ffhq.pkl"
    OUTPUT_DIR = "./checkpoints_v2"

    # data
    IMG_SIZE = 256
    BATCH_SIZE = 24  # A100 80GB: 큰 배치 사이즈 (8로 시작, 메모리 여유 있으면 16까지 가능)
    NUM_WORKERS = 4  # A100: 더 많은 워커 사용 가능

    # train
    EPOCHS = 50
    LR = 0.001  # A100 최적화: 학습률 증가
    WEIGHT_DECAY = 1e-4
    USE_AMP = True  # Mixed Precision Training 활성화
    
    # Loss 가중치
    W_MSE = 1.0      # MSE Loss 가중치
    W_COS = 1.0      # Cosine Similarity Loss 가중치
    W_ID = 1.0       # ID Loss (FaceNet) 가중치 (이미지 품질)
    W_LPIPS = 0.8    # LPIPS Loss 가중치 (시각적 유사도)
    
    # 기존 호환성 (deprecated, W_COS 사용)
    ID_LOSS_WEIGHT = 0.5
    EARLY_STOP_PATIENCE = 20  # 조기 종료 patience

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_models(cfg: TrainV2Config):
    """사전 학습된 모델들 로드 (e4e, StyleGAN2, 평가용 모델)"""
    print("[1/4] Loading Pretrained Models...")
    ckpt = torch.load(cfg.E4E_CKPT, map_location="cpu")
    opts = ckpt["opts"]
    opts["checkpoint_path"] = cfg.E4E_CKPT
    opts = argparse.Namespace(**opts)
    e4e = pSp(opts).to(cfg.DEVICE).eval()

    with open(cfg.STYLEGAN_PKL, "rb") as f:
        G = legacy.load_network_pkl(f)["G_ema"].to(cfg.DEVICE).eval()
    
    # 평가용 모델 로드 (ID Loss, LPIPS Loss)
    facenet = None
    lpips_loss = None
    if HAS_EVAL_LIBS:
        print("[2/4] Loading Evaluation Models (FaceNet, LPIPS)...")
        facenet = InceptionResnetV1(pretrained='vggface2').to(cfg.DEVICE).eval()
        lpips_loss = lpips.LPIPS(net='alex').to(cfg.DEVICE).eval()
        
        # Freeze 평가 모델
        for param in facenet.parameters():
            param.requires_grad = False
        for param in lpips_loss.parameters():
            param.requires_grad = False
    else:
        print("[2/4] Skipping Evaluation Models (libraries not installed)")
    
    # Freeze 사전 학습 모델
    for param in e4e.parameters():
        param.requires_grad = False
    for param in G.parameters():
        param.requires_grad = False

    return e4e, G, facenet, lpips_loss


def build_loader(cfg: TrainV2Config, mapping_csv: str):
    tfm = transforms.Compose(
        [
            transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    ds = FamilyDataset(mapping_file_path=mapping_csv, transform=tfm, validate_data=True)
    return DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=cfg.NUM_WORKERS, drop_last=True)


def parse_range(s: str):
    a, b = s.split("-")
    return (int(a), int(b))


def group_s_code_by_blocks(G, s_code_per_layer):
    """
    per_layer S-code 리스트를 SynthesisNetwork가 기대하는 블록별 그룹으로 변환.
    extract_s_code_from_ws가 반환하는 per_layer는 이미 블록 순서대로 정렬되어 있으므로,
    그대로 사용하면 됩니다.
    """
    return s_code_per_layer


def main():
    parser = argparse.ArgumentParser(description="GeneX v2.0 Phase-1 training (S-space SplitFusion)")
    parser.add_argument("--mapping_csv", type=str, default=TrainV2Config.MAPPING_CSV)
    parser.add_argument("--out_dir", type=str, default=TrainV2Config.OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=TrainV2Config.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=TrainV2Config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=TrainV2Config.LR)
    parser.add_argument("--split_coarse", type=str, default="0-4")
    parser.add_argument("--split_medium", type=str, default="4-8")
    parser.add_argument("--split_fine", type=str, default="8-18")
    parser.add_argument("--id_loss_weight", type=float, default=TrainV2Config.ID_LOSS_WEIGHT,
                        help="ID Loss (Cosine Similarity) 가중치 (기본: 0.5)")
    parser.add_argument("--early_stop_patience", type=int, default=TrainV2Config.EARLY_STOP_PATIENCE,
                        help="조기 종료 patience (N epoch 동안 개선 없으면 종료, 기본: 7)")
    args = parser.parse_args()

    cfg = TrainV2Config()
    cfg.MAPPING_CSV = args.mapping_csv
    cfg.OUTPUT_DIR = args.out_dir
    cfg.EPOCHS = args.epochs
    cfg.BATCH_SIZE = args.batch_size
    cfg.LR = args.lr
    cfg.ID_LOSS_WEIGHT = args.id_loss_weight
    cfg.EARLY_STOP_PATIENCE = args.early_stop_patience

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    e4e, G, facenet, lpips_loss = load_models(cfg)
    loader = build_loader(cfg, cfg.MAPPING_CSV)
    
    # Mixed Precision Training 설정
    scaler = GradScaler() if cfg.USE_AMP else None

    split = SplitSpec(
        coarse_layers=parse_range(args.split_coarse),
        medium_layers=parse_range(args.split_medium),
        fine_layers=parse_range(args.split_fine),
    )

    # s_dims는 첫 배치에서 추출해 결정 (StyleGAN config 고정이라는 가정)
    batch = next(iter(loader))
    father_img, mother_img, child_img = batch
    father_img = father_img.to(cfg.DEVICE)
    mother_img = mother_img.to(cfg.DEVICE)
    child_img = child_img.to(cfg.DEVICE)
    with torch.no_grad():
        _, w_f = e4e(father_img, randomize_noise=False, return_latents=True)
        _, w_m = e4e(mother_img, randomize_noise=False, return_latents=True)
        s_f = extract_s_code_from_ws(G, w_f)
        s_m = extract_s_code_from_ws(G, w_m)
    s_dims = s_f.dims

    print("[3/4] Initializing Fusion MLP...")
    model = SplitFusionBlock(s_dims=s_dims, split=split).to(cfg.DEVICE).train()
    optimizer = optim.Adam(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)

    print("[4/4] Starting Training Loop...")
    print("=" * 60)
    print("GeneX v3.0 A100 Training (S-space + Image Quality)")
    print(f"- device: {cfg.DEVICE}")
    print(f"- epochs: {cfg.EPOCHS}")
    print(f"- batch: {cfg.BATCH_SIZE}")
    print(f"- AMP: {cfg.USE_AMP}")
    print(f"- s_layers: {len(s_dims)}")
    print(f"- s_flat_dim: {sum(s_dims)}")
    print(f"- Loss weights: MSE={cfg.W_MSE}, COS={cfg.W_COS}, ID={cfg.W_ID}, LPIPS={cfg.W_LPIPS}")
    print(f"- Early stop patience: {cfg.EARLY_STOP_PATIENCE}")
    if not HAS_EVAL_LIBS:
        print("⚠️  Warning: ID Loss와 LPIPS Loss가 비활성화됩니다 (라이브러리 미설치)")
    print("=" * 60)

    # 조기 종료 관련 변수
    best_loss = float('inf')
    patience_counter = 0

    for epoch in range(cfg.EPOCHS):
        running_losses = {"mse": 0.0, "cos": 0.0, "id": 0.0, "lpips": 0.0, "total": 0.0}
        steps = 0
        
        # 단일 프로그레스 바
        loop = tqdm(loader, desc=f"Epoch {epoch+1:03d}/{cfg.EPOCHS}")
        
        for father_img, mother_img, child_img in loop:
            father_img = father_img.to(cfg.DEVICE)
            mother_img = mother_img.to(cfg.DEVICE)
            child_img = child_img.to(cfg.DEVICE)

            # Mixed Precision Training 사용
            with autocast(enabled=cfg.USE_AMP):
                # 1. S-code 추출 (Freeze)
                with torch.no_grad():
                    _, w_f = e4e(father_img, randomize_noise=False, return_latents=True)
                    _, w_m = e4e(mother_img, randomize_noise=False, return_latents=True)
                    _, w_c = e4e(child_img, randomize_noise=False, return_latents=True)

                    s_f = extract_s_code_from_ws(G, w_f)
                    s_m = extract_s_code_from_ws(G, w_m)
                    s_c_target = extract_s_code_from_ws(G, w_c)

                # 2. MLP Forward (Trainable)
                pred_s_flat = model(s_f.flat, s_m.flat)

                # 3. 실제 이미지 생성 (ID Loss, LPIPS Loss 계산용)
                if HAS_EVAL_LIBS and facenet is not None and lpips_loss is not None:
                    # S-code를 이미지로 변환
                    pred_s_list = unflatten_s_code(pred_s_flat, s_dims)
                    pred_s_grouped = group_s_code_by_blocks(G, pred_s_list)
                    
                    # StyleGAN으로 이미지 생성 (1024x1024)
                    img_gen_1024 = G.synthesis(ws=None, styles=pred_s_grouped, noise_mode='const')
                    img_gen_1024 = img_gen_1024.clamp(-1, 1)
                    
                    # 다양한 해상도로 리사이즈
                    img_gen_256 = F.interpolate(img_gen_1024, size=(256, 256), mode='bilinear', align_corners=False)
                    img_gen_160 = F.interpolate(img_gen_1024, size=(160, 160), mode='bilinear', align_corners=False)
                    img_real_160 = F.interpolate(child_img, size=(160, 160), mode='bilinear', align_corners=False)
                    
                    # FaceNet 입력: (0, 1) 범위로 변환
                    face_gen = (img_gen_160 + 1) / 2
                    face_real = (img_real_160 + 1) / 2
                    
                    # ID Loss: FaceNet embedding 기반 Cosine Similarity
                    emb_gen = facenet(face_gen)
                    emb_real = facenet(face_real)
                    loss_id = 1.0 - F.cosine_similarity(emb_gen, emb_real, dim=1).mean()
                    
                    # LPIPS Loss: 시각적 유사도
                    loss_lpips = lpips_loss(img_gen_256, child_img).mean()
                else:
                    # 평가 라이브러리가 없으면 0으로 설정
                    loss_id = torch.tensor(0.0, device=cfg.DEVICE)
                    loss_lpips = torch.tensor(0.0, device=cfg.DEVICE)

                # 4. Loss 계산
                # A. MSE Loss: S-space 벡터 값의 차이
                loss_mse = F.mse_loss(pred_s_flat, s_c_target.flat)
                
                # B. Cosine Loss: S-space 벡터 방향성 일치
                cos_sim = F.cosine_similarity(pred_s_flat, s_c_target.flat, dim=1)
                loss_cos = 1.0 - cos_sim.mean()
                
                # C. 최종 Loss 합산
                total_loss = (cfg.W_MSE * loss_mse) + \
                             (cfg.W_COS * loss_cos) + \
                             (cfg.W_ID * loss_id) + \
                             (cfg.W_LPIPS * loss_lpips)

            # 5. Backward & Update (Mixed Precision)
            optimizer.zero_grad(set_to_none=True)
            if cfg.USE_AMP and scaler is not None:
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                optimizer.step()

            # 6. 로깅
            running_losses["mse"] += loss_mse.item()
            running_losses["cos"] += loss_cos.item()
            running_losses["id"] += loss_id.item() if isinstance(loss_id, torch.Tensor) else loss_id
            running_losses["lpips"] += loss_lpips.item() if isinstance(loss_lpips, torch.Tensor) else loss_lpips
            running_losses["total"] += total_loss.item()
            steps += 1
            
            # 프로그레스 바 업데이트 (10 배치마다)
            if steps % 10 == 0:
                current_avg = running_losses["total"] / steps
                loop.set_postfix({
                    'loss': f'{current_avg:.6f}',
                    'mse': f'{running_losses["mse"]/steps:.6f}',
                    'cos': f'{running_losses["cos"]/steps:.6f}',
                    'id': f'{running_losses["id"]/steps:.6f}',
                    'lpips': f'{running_losses["lpips"]/steps:.6f}'
                })
        
        # 평균 Loss 계산
        avg_total = running_losses["total"] / max(1, steps)
        avg_mse = running_losses["mse"] / max(1, steps)
        avg_cos = running_losses["cos"] / max(1, steps)
        avg_id = running_losses["id"] / max(1, steps)
        avg_lpips = running_losses["lpips"] / max(1, steps)
        
        # Epoch 종료 메시지
        print(f"\n[Epoch {epoch+1:03d}/{cfg.EPOCHS}] Total={avg_total:.6f} | "
              f"MSE={avg_mse:.6f} | COS={avg_cos:.6f} | ID={avg_id:.6f} | LPIPS={avg_lpips:.6f}", end="")
        
        # 베스트 모델 저장 및 조기 종료 체크
        if avg_total < best_loss:
            best_loss = avg_total
            patience_counter = 0
            # 베스트 모델 저장
            best_ckpt_path = os.path.join(cfg.OUTPUT_DIR, "split_fusion_best.pt")
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "split": asdict(split),
                    "s_dims": s_dims,
                    "best_loss": best_loss,
                    "patience_counter": patience_counter,
                    "cfg": {k: str(getattr(cfg, k)) for k in dir(cfg) if k.isupper()},
                },
                best_ckpt_path,
            )
            print(f" [BEST] patience={patience_counter}/{cfg.EARLY_STOP_PATIENCE}")
        else:
            patience_counter += 1
            print(f" [patience={patience_counter}/{cfg.EARLY_STOP_PATIENCE}]")

        # 주기적 체크포인트 저장 (모든 epoch마다)
        ckpt_path = os.path.join(cfg.OUTPUT_DIR, f"split_fusion_epoch_{epoch+1:03d}.pt")
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "split": asdict(split),
                "s_dims": s_dims,
                "best_loss": best_loss,
                "patience_counter": patience_counter,
                "cfg": {k: str(getattr(cfg, k)) for k in dir(cfg) if k.isupper()},
            },
            ckpt_path,
        )

        # 조기 종료 체크
        if patience_counter >= cfg.EARLY_STOP_PATIENCE:
            print(f"\n{'='*60}")
            print(f"조기 종료: {cfg.EARLY_STOP_PATIENCE} epoch 동안 개선 없음")
            print(f"베스트 Loss: {best_loss:.6f} (Epoch {epoch+1 - patience_counter})")
            print(f"{'='*60}")
            break

    print("\n" + "="*60)
    print("[DONE] v2 Phase-1 training finished.")
    print(f"베스트 Loss: {best_loss:.6f}")
    print(f"총 학습 Epoch: {epoch+1}/{cfg.EPOCHS}")
    print("="*60)


if __name__ == "__main__":
    main()


