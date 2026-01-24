"""
train_v2.py
===========
GeneX v2.0 (Phase 1) 학습 스크립트:

목표:
- e4e로 (father, mother, child_real) 이미지를 ws(W+)로 인코딩
- StyleGAN2-ADA Generator의 affine(modulation) 출력으로부터 S-code를 추출 (ws -> S)
- 3-Split Fusion MLP가 (S_father, S_mother) -> S_child_real 을 회귀하도록 학습

이 Phase 1은 "S-space에서의 상속 융합" 자체를 학습하는 단계이며,
S_child를 직접 generator에 넣어 이미지로 만드는 단계는 Phase 1 이후에 추가 구현한다.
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
from tqdm import tqdm

sys.path.append("stylegan2")

from my_dataloader import FamilyDataset
from e4e.models.psp import pSp
from stylegan2 import legacy

from s_space import extract_s_code_from_ws
from my_models_v2 import SplitFusionBlock, SplitSpec


class TrainV2Config:
    # paths
    MAPPING_CSV = "./data/ff_database_map.csv"
    E4E_CKPT = "./pretrained_models/e4e_ffhq_encode.pt"
    STYLEGAN_PKL = "./pretrained_models/ffhq.pkl"
    OUTPUT_DIR = "./checkpoints_v2"

    # data
    IMG_SIZE = 256
    BATCH_SIZE = 16  # A100 80GB: 큰 배치 사이즈 사용 (기본값, --batch_size로 오버라이드 가능)
    NUM_WORKERS = 4  # A100: 더 많은 워커 사용 가능

    # train
    EPOCHS = 10
    LR = 1e-4
    WEIGHT_DECAY = 0.0
    ID_LOSS_WEIGHT = 0.5  # ID Loss (Cosine Similarity) 가중치
    EARLY_STOP_PATIENCE = 7  # 조기 종료 patience (N epoch 동안 개선 없으면 종료)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_models(cfg: TrainV2Config):
    ckpt = torch.load(cfg.E4E_CKPT, map_location="cpu")
    opts = ckpt["opts"]
    opts["checkpoint_path"] = cfg.E4E_CKPT
    opts = argparse.Namespace(**opts)
    e4e = pSp(opts).to(cfg.DEVICE).eval()

    with open(cfg.STYLEGAN_PKL, "rb") as f:
        G = legacy.load_network_pkl(f)["G_ema"].to(cfg.DEVICE).eval()

    return e4e, G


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

    e4e, G = load_models(cfg)
    loader = build_loader(cfg, cfg.MAPPING_CSV)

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

    model = SplitFusionBlock(s_dims=s_dims, split=split).to(cfg.DEVICE).train()
    optimizer = optim.Adam(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    mse = nn.MSELoss()

    print("=" * 60)
    print("GeneX v2.0 Phase-1 Training (S-space)")
    print(f"- device: {cfg.DEVICE}")
    print(f"- epochs: {cfg.EPOCHS}")
    print(f"- batch: {cfg.BATCH_SIZE}")
    print(f"- s_layers: {len(s_dims)}")
    print(f"- s_flat_dim: {sum(s_dims)}")
    print(f"- ID Loss weight: {cfg.ID_LOSS_WEIGHT}")
    print(f"- Early stop patience: {cfg.EARLY_STOP_PATIENCE}")
    print("=" * 60)

    # 조기 종료 관련 변수
    best_loss = float('inf')
    patience_counter = 0

    # Epoch 진행도 바
    epoch_pbar = tqdm(range(cfg.EPOCHS), desc="Training", unit="epoch", position=0, leave=True)
    
    for epoch in epoch_pbar:
        running = 0.0
        steps = 0
        
        # 배치 진행도 바 (각 epoch마다 새로 생성)
        batch_pbar = tqdm(loader, desc=f"Epoch {epoch+1:03d}/{cfg.EPOCHS}", 
                       unit="batch", position=1, leave=False, ncols=100)
        
        for father_img, mother_img, child_img in batch_pbar:
            father_img = father_img.to(cfg.DEVICE)
            mother_img = mother_img.to(cfg.DEVICE)
            child_img = child_img.to(cfg.DEVICE)

            with torch.no_grad():
                _, w_f = e4e(father_img, randomize_noise=False, return_latents=True)
                _, w_m = e4e(mother_img, randomize_noise=False, return_latents=True)
                _, w_c = e4e(child_img, randomize_noise=False, return_latents=True)

                s_f = extract_s_code_from_ws(G, w_f)
                s_m = extract_s_code_from_ws(G, w_m)
                s_c = extract_s_code_from_ws(G, w_c)

            pred = model(s_f.flat, s_m.flat)
            
            # 1. 기존 MSE Loss (S-space 벡터 회귀)
            loss_mse = mse(pred, s_c.flat)
            
            # 2. ID Loss: Cosine Similarity 기반 (벡터 방향성 일치 유도)
            # Cosine Similarity는 [-1, 1] 범위이므로, 1에서 빼서 Loss로 변환
            # pred와 s_c.flat의 평균 Cosine Similarity를 최대화 (Loss는 최소화)
            cos_sim = F.cosine_similarity(pred, s_c.flat, dim=1)  # [batch_size]
            loss_cos = 1 - cos_sim.mean()  # [0, 2] 범위, 0에 가까울수록 좋음
            
            # 3. 최종 Loss 합산
            total_loss = loss_mse + cfg.ID_LOSS_WEIGHT * loss_cos

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            running += total_loss.item()
            steps += 1
            
            # 배치 진행도 바 업데이트 (실시간 Loss 표시)
            current_avg = running / steps
            batch_pbar.set_postfix({
                'loss': f'{current_avg:.6f}',
                'mse': f'{loss_mse.item():.6f}',
                'cos': f'{loss_cos.item():.6f}'
            })
        
        # 배치 진행도 바 종료
        batch_pbar.close()
        
        avg = running / max(1, steps)
        
        # Epoch 진행도 바 업데이트
        status_msg = f"loss={avg:.6f}"
        if avg < best_loss:
            status_msg += " [BEST]"
        else:
            status_msg += f" [patience={patience_counter}/{cfg.EARLY_STOP_PATIENCE}]"
        epoch_pbar.set_postfix_str(status_msg)
        
        # 베스트 모델 저장 및 조기 종료 체크
        if avg < best_loss:
            best_loss = avg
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
            # 베스트 모델 저장 완료 (로그는 epoch_pbar에 이미 표시됨)
            pass
        else:
            patience_counter += 1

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


