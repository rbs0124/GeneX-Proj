# train.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import lpips
from tqdm import tqdm
import os
os.environ['TORCH_CUDA_ARCH_LIST'] = '8.6'
import pickle
import sys
import argparse

sys.path.append('stylegan2')

# --- 직접 구현한 모듈 임포트 ---
from my_dataloader import FamilyDataset
from my_models import InheritanceMLP

# --- 클론한 외부 저장소 임포트 (e4e, stylegan2 폴더를 Sources Root로 지정했기 때문에 가능) ---
from e4e.models.psp import pSp
from stylegan2 import legacy


# --- 하이퍼파라미터 및 경로 설정 ---
class Config:
    DATASET_MAP_PATH = './data/ff_database_map.csv'
    E4E_CHECKPOINT_PATH = './pretrained_models/e4e_ffhq_encode.pt'
    STYLEGAN2_CHECKPOINT_PATH = './pretrained_models/ffhq.pkl'
    OUTPUT_DIR = './checkpoints'
    SAMPLE_DIR = './generated_samples'

    IMG_SIZE = 256
    BATCH_SIZE = 2  # RTX 3070 (8GB VRAM)에 맞춰 작은 배치 크기로 시작
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    PHASE1_EPOCHS = 50
    PHASE1_LR = 1e-4

    PHASE2_EPOCHS = 100
    PHASE2_LR_MLP = 1e-5
    PHASE2_LR_BASE = 2e-7

    W_LATENT = 1.0
    W_LPIPS = 0.8


# === 헬퍼 함수: 모델 로드 (완성된 버전) ===
def load_models(cfg):
    print("Loading pre-trained models...")

    # e4e 인코더 로드
    ckpt = torch.load(cfg.E4E_CHECKPOINT_PATH, map_location='cpu', weight_only=True)
    opts = ckpt['opts']
    opts['checkpoint_path'] = cfg.E4E_CHECKPOINT_PATH
    opts = argparse.Namespace(**opts)
    e4e_encoder = pSp(opts).to(cfg.DEVICE)
    e4e_encoder.eval()
    print("e4e encoder loaded.")

    # StyleGAN2 생성기 로드
    with open(cfg.STYLEGAN2_CHECKPOINT_PATH, 'rb') as f:
        stylegan_generator = legacy.load_network_pkl(f)['G_ema'].to(cfg.DEVICE)
        stylegan_generator.eval()
    print("StyleGAN2 generator loaded.")

    # 상속 네트워크(MLP) 인스턴스 생성
    inheritance_mlp = InheritanceMLP().to(cfg.DEVICE)

    # LPIPS 손실 함수 로드
    lpips_loss_fn = lpips.LPIPS(net='alex').to(cfg.DEVICE).eval()

    return e4e_encoder, stylegan_generator, inheritance_mlp, lpips_loss_fn


# === 1차 파인 튜닝 함수 ===
def train_phase1(cfg, e4e_encoder, inheritance_mlp, dataloader):
    print("\n--- Starting Phase 1: Training Inheritance Network Only ---")

    for param in e4e_encoder.parameters():
        param.requires_grad = False

    optimizer = optim.Adam(inheritance_mlp.parameters(), lr=cfg.PHASE1_LR)
    mse_loss = nn.MSELoss()

    inheritance_mlp.train()
    for epoch in range(cfg.PHASE1_EPOCHS):
        loop = tqdm(dataloader, desc=f"Phase 1, Epoch {epoch + 1}/{cfg.PHASE1_EPOCHS}")
        for i, (father_img, mother_img, child_img) in enumerate(loop):
            if father_img is None: continue  # 데이터 로딩 실패 시 건너뛰기
            father_img, mother_img, child_img = father_img.to(cfg.DEVICE), mother_img.to(cfg.DEVICE), child_img.to(
                cfg.DEVICE)

            optimizer.zero_grad()

            with torch.no_grad():
                # forward 호출 시 return_latents=True를 추가하고, 두 번째 반환 값인 잠재 벡터 w+를 받습니다.
                _, w_father = e4e_encoder.forward(father_img, randomize_noise=False, return_latents=True)
                _, w_mother = e4e_encoder.forward(mother_img, randomize_noise=False, return_latents=True)
                _, w_child_real = e4e_encoder.forward(child_img, randomize_noise=False, return_latents=True)

            w_child_predicted = inheritance_mlp(w_father, w_mother)

            loss = mse_loss(w_child_predicted, w_child_real)

            loss.backward()
            optimizer.step()

            loop.set_postfix(loss=loss.item())

        torch.save(inheritance_mlp.state_dict(), os.path.join(cfg.OUTPUT_DIR, f"mlp_phase1_epoch_{epoch + 1}.pt"))


# === 2차 파인 튜닝 함수 (일단 비워둠) ===
def train_phase2(cfg, e4e_encoder, stylegan_generator, inheritance_mlp, dataloader, lpips_loss_fn):
    print("\n--- Starting Phase 2: Fine-tuning Full System ---")
    # 2차 파인 튜닝 코드는 1차 학습이 성공적으로 끝난 뒤에 이어서 작성하는 것을 추천합니다.
    pass


# === 메인 실행 함수 ===
def main():
    cfg = Config()
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    os.makedirs(cfg.SAMPLE_DIR, exist_ok=True)

    # 1. 모델 로드
    e4e_encoder, stylegan_generator, inheritance_mlp, lpips_loss_fn = load_models(cfg)

    # 2. 데이터 로더 준비
    transform = transforms.Compose([
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    dataset = FamilyDataset(mapping_file_path=cfg.DATASET_MAP_PATH, transform=transform)
    dataloader = DataLoader(dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

    # 3. 1차 파인 튜닝 실행
    train_phase1(cfg, e4e_encoder, inheritance_mlp, dataloader)

    # 4. 2차 파인 튜닝은 나중에 실행
    # inheritance_mlp.load_state_dict(...)
    # train_phase2(...)

    print("\n--- Phase 1 Training Finished ---")


if __name__ == '__main__':
    main()