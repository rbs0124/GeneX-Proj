import os
import sys
import json
import math
import argparse
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.models import inception_v3, Inception_V3_Weights
from tqdm import tqdm
import numpy as np


# --- 경로 설정 (e4e, stylegan2 모듈 사용) ---
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
E4E_PATH = os.path.join(PROJECT_ROOT, 'e4e')
if E4E_PATH not in sys.path:
    sys.path.insert(0, E4E_PATH)
if 'stylegan2' not in sys.path:
    sys.path.append('stylegan2')

from my_dataloader import FamilyDataset
from my_models import InheritanceMLP
from stylegan2 import legacy
from models.psp import pSp
from criteria.id_loss import IDLoss


class EvaluationConfig:
    """평가 스크립트 기본 설정"""

    def __init__(self, args):
        self.MAPPING_CSV = args.mapping_csv
        self.CHECKPOINT_PATH = args.checkpoint
        self.E4E_CHECKPOINT_PATH = args.e4e_ckpt
        self.STYLEGAN_PKL_PATH = args.stylegan_ckpt
        self.BATCH_SIZE = args.batch_size
        self.NUM_WORKERS = args.num_workers
        self.DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.IMG_SIZE = args.img_size
        self.MAX_SAMPLES = args.max_samples
        self.OUTPUT_JSON = args.output_json
        self.VALIDATE_DATASET = args.validate_dataset
        self.MLP_HIDDEN_DIM = 512
        self.MLP_DROPOUT = 0.1
        self.MLP_USE_FILM = True
        self.MLP_USE_ATTENTION = True
        self.FAMILY_CLASSIFIER_PATH = args.family_classifier


class FamilyRelationClassifier(nn.Module):
    """
    부모-자녀 여부 판별용 간단한 분류기
    (ArcFace 512차 임베딩 2개를 이어붙여 확률 출력)
    """

    def __init__(self, embed_dim=512, hidden_dim=512, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, parent_embed, child_embed):
        x = torch.cat([parent_embed, child_embed], dim=1)
        return self.net(x)


def load_evaluation_models(cfg):
    """e4e / StyleGAN2 / InheritanceMLP / IDLoss / FamilyClassifier 로드"""
    print("모델 로딩 중...")

    ckpt = torch.load(cfg.E4E_CHECKPOINT_PATH, map_location='cpu')
    opts = ckpt['opts']
    opts['checkpoint_path'] = cfg.E4E_CHECKPOINT_PATH
    opts = argparse.Namespace(**opts)
    e4e_encoder = pSp(opts).to(cfg.DEVICE)
    e4e_encoder.eval()
    print("[OK] e4e encoder loaded")

    with open(cfg.STYLEGAN_PKL_PATH, 'rb') as f:
        stylegan_generator = legacy.load_network_pkl(f)['G_ema'].to(cfg.DEVICE)
        stylegan_generator.eval()
    print("[OK] StyleGAN2 generator loaded")

    inheritance_mlp = InheritanceMLP(
        num_layers=18,
        latent_dim=512,
        hidden_dim=cfg.MLP_HIDDEN_DIM,
        use_film=cfg.MLP_USE_FILM,
        use_attention=cfg.MLP_USE_ATTENTION,
        dropout=cfg.MLP_DROPOUT,
    ).to(cfg.DEVICE)

    checkpoint = torch.load(cfg.CHECKPOINT_PATH, map_location=cfg.DEVICE)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        inheritance_mlp.load_state_dict(checkpoint['model_state_dict'])
    else:
        inheritance_mlp.load_state_dict(checkpoint)
    inheritance_mlp.eval()
    print(f"[OK] InheritanceMLP loaded from {cfg.CHECKPOINT_PATH}")

    id_model = IDLoss().to(cfg.DEVICE)
    id_model.eval()
    print("[OK] ArcFace (IDLoss) loaded")

    family_classifier = None
    if cfg.FAMILY_CLASSIFIER_PATH:
        classifier_ckpt = torch.load(cfg.FAMILY_CLASSIFIER_PATH, map_location=cfg.DEVICE)
        family_classifier = FamilyRelationClassifier().to(cfg.DEVICE)
        state_dict = classifier_ckpt.get('model_state_dict', classifier_ckpt)
        family_classifier.load_state_dict(state_dict)
        family_classifier.eval()
        print(f"[OK] Family relation classifier loaded from {cfg.FAMILY_CLASSIFIER_PATH}")
    else:
        print("[INFO] Family relation classifier not provided (skipping metric)")

    return e4e_encoder, stylegan_generator, inheritance_mlp, id_model, family_classifier


def prepare_dataloader(cfg):
    """평가용 데이터로더 준비"""
    transform = transforms.Compose([
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    dataset = FamilyDataset(
        mapping_file_path=cfg.MAPPING_CSV,
        transform=transform,
        validate_data=cfg.VALIDATE_DATASET,
    )

    if cfg.MAX_SAMPLES:
        indices = list(range(min(cfg.MAX_SAMPLES, len(dataset))))
        dataset = Subset(dataset, indices)

    loader = DataLoader(
        dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
    )
    return loader


def convert_to_inception_input(images):
    """[-1, 1] 범위를 [0, 1]로 변환 후 Inception 입력 크기(299)로 리사이즈"""
    images = (images.clamp(-1, 1) + 1) / 2
    images = F.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)
    return images


class InceptionFeatureExtractor(nn.Module):
    """FID 계산용 InceptionV3 특징 추출기 (pool3 출력)"""

    def __init__(self, device):
        super().__init__()
        self.inception = inception_v3(
            weights=Inception_V3_Weights.DEFAULT,
            aux_logits=True,  # 사전학습 가중치 로드 시 True 필요
        ).to(device)
        # 평가 시에는 보조 분류기 불필요하므로 False로 설정
        self.inception.aux_logits = False
        self.inception.fc = nn.Identity()
        self.inception.eval()
        for param in self.inception.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def forward(self, images):
        images = convert_to_inception_input(images)
        return self.inception(images)


def calculate_activation_statistics(activations):
    activations = np.concatenate(activations, axis=0)
    mu = np.mean(activations, axis=0)
    sigma = np.cov(activations, rowvar=False)
    return mu, sigma


def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    mu1 = torch.from_numpy(mu1)
    mu2 = torch.from_numpy(mu2)
    sigma1 = torch.from_numpy(sigma1)
    sigma2 = torch.from_numpy(sigma2)

    diff = mu1 - mu2
    cov_prod = sigma1 @ sigma2
    cov_prod = (cov_prod + cov_prod.t()) * 0.5
    eigvals, eigvecs = torch.linalg.eigh(cov_prod + torch.eye(cov_prod.size(0)) * eps)
    sqrt_cov = eigvecs @ torch.diag(torch.sqrt(torch.clamp(eigvals, min=0))) @ eigvecs.t()

    trace = torch.trace(sigma1 + sigma2 - 2 * sqrt_cov)
    fid = diff.dot(diff) + trace
    return fid.item()


@torch.no_grad()
def evaluate(cfg):
    (
        e4e_encoder,
        stylegan_generator,
        inheritance_mlp,
        id_model,
        family_classifier,
    ) = load_evaluation_models(cfg)

    loader = prepare_dataloader(cfg)
    inception_extractor = InceptionFeatureExtractor(cfg.DEVICE)

    arcface_sums = defaultdict(float)
    latent_sums = defaultdict(float)
    arcface_counts = 0

    fid_pred_acts = []
    fid_real_acts = []

    total_samples = 0

    for batch in tqdm(loader, desc="평가 진행 중"):
        father_img, mother_img, child_img = batch
        father_img = father_img.to(cfg.DEVICE)
        mother_img = mother_img.to(cfg.DEVICE)
        child_img = child_img.to(cfg.DEVICE)
        batch_size = father_img.size(0)

        _, w_father = e4e_encoder(father_img, randomize_noise=False, return_latents=True)
        _, w_mother = e4e_encoder(mother_img, randomize_noise=False, return_latents=True)
        _, w_child_real = e4e_encoder(child_img, randomize_noise=False, return_latents=True)

        w_child_pred = inheritance_mlp(w_father, w_mother)

        child_pred_img = stylegan_generator.synthesis(w_child_pred, noise_mode='const')
        child_pred_img = F.interpolate(child_pred_img, size=(cfg.IMG_SIZE, cfg.IMG_SIZE), mode='bilinear', align_corners=False)

        # ArcFace 임베딩
        father_embed = F.normalize(id_model.extract_feats(father_img), dim=1)
        mother_embed = F.normalize(id_model.extract_feats(mother_img), dim=1)
        child_real_embed = F.normalize(id_model.extract_feats(child_img), dim=1)
        child_pred_embed = F.normalize(id_model.extract_feats(child_pred_img), dim=1)

        arcface_sums['pred_real'] += F.cosine_similarity(child_pred_embed, child_real_embed, dim=1).sum().item()
        arcface_sums['pred_father'] += F.cosine_similarity(child_pred_embed, father_embed, dim=1).sum().item()
        arcface_sums['pred_mother'] += F.cosine_similarity(child_pred_embed, mother_embed, dim=1).sum().item()
        arcface_sums['real_father'] += F.cosine_similarity(child_real_embed, father_embed, dim=1).sum().item()
        arcface_sums['real_mother'] += F.cosine_similarity(child_real_embed, mother_embed, dim=1).sum().item()
        arcface_counts += batch_size

        midpoint = 0.5 * (w_father + w_mother)
        pred_distance = torch.norm(w_child_pred - midpoint, dim=2).mean(dim=1)
        real_distance = torch.norm(w_child_real - midpoint, dim=2).mean(dim=1)
        pred_real_gap = torch.norm(w_child_pred - w_child_real, dim=2).mean(dim=1)

        latent_sums['pred_mid'] += pred_distance.sum().item()
        latent_sums['real_mid'] += real_distance.sum().item()
        latent_sums['pred_real_gap'] += pred_real_gap.sum().item()

        # FID activations
        fid_pred_acts.append(inception_extractor(child_pred_img).cpu().numpy())
        fid_real_acts.append(inception_extractor(child_img).cpu().numpy())

        # Family classifier score
        if family_classifier is not None:
            father_prob = torch.sigmoid(family_classifier(father_embed, child_pred_embed)).mean().item()
            mother_prob = torch.sigmoid(family_classifier(mother_embed, child_pred_embed)).mean().item()
            arcface_sums['family_parent_prob'] += father_prob * batch_size
            arcface_sums['family_mother_prob'] += mother_prob * batch_size

        total_samples += batch_size

        if cfg.MAX_SAMPLES and total_samples >= cfg.MAX_SAMPLES:
            break

    fid_mu_pred, fid_sigma_pred = calculate_activation_statistics(fid_pred_acts)
    fid_mu_real, fid_sigma_real = calculate_activation_statistics(fid_real_acts)
    fid_score = frechet_distance(fid_mu_pred, fid_sigma_pred, fid_mu_real, fid_sigma_real)

    results = {
        'num_samples': arcface_counts,
        'arcface_similarity': {
            'pred_vs_real': arcface_sums['pred_real'] / arcface_counts,
            'pred_vs_father': arcface_sums['pred_father'] / arcface_counts,
            'pred_vs_mother': arcface_sums['pred_mother'] / arcface_counts,
            'real_vs_father': arcface_sums['real_father'] / arcface_counts,
            'real_vs_mother': arcface_sums['real_mother'] / arcface_counts,
        },
        'latent_metrics': {
            'pred_vs_midpoint': latent_sums['pred_mid'] / arcface_counts,
            'real_vs_midpoint': latent_sums['real_mid'] / arcface_counts,
            'pred_vs_real_distance': latent_sums['pred_real_gap'] / arcface_counts,
        },
        'fid_score': fid_score,
    }

    if family_classifier is not None and 'family_parent_prob' in arcface_sums:
        results['family_classifier'] = {
            'father_pair_prob': arcface_sums['family_parent_prob'] / arcface_counts,
            'mother_pair_prob': arcface_sums['family_mother_prob'] / arcface_counts,
        }

    os.makedirs(os.path.dirname(cfg.OUTPUT_JSON), exist_ok=True)
    with open(cfg.OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n===== 평가 결과 =====")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n[OK] 결과 저장: {cfg.OUTPUT_JSON}")


def parse_args():
    parser = argparse.ArgumentParser(description="GeneX 모델 정량 평가 스크립트")
    parser.add_argument('--mapping_csv', type=str, default='./data/ff_database_map.csv', help='평가용 매핑 CSV 경로')
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/best_mlp_phase1.pt', help='학습된 MLP 체크포인트')
    parser.add_argument('--e4e_ckpt', type=str, default='./pretrained_models/e4e_ffhq_encode.pt', help='e4e 체크포인트 경로')
    parser.add_argument('--stylegan_ckpt', type=str, default='./pretrained_models/ffhq.pkl', help='StyleGAN2 pkl 경로')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--img_size', type=int, default=256)
    parser.add_argument('--max_samples', type=int, default=None, help='평가에 사용할 최대 샘플 수')
    parser.add_argument('--output_json', type=str, default='./logs/eval_metrics.json')
    parser.add_argument('--family_classifier', type=str, default=None, help='부모-자녀 판별기 체크포인트 (선택)')
    parser.add_argument('--validate_dataset', action='store_true', help='평가 전에 데이터셋 전체 검증')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    config = EvaluationConfig(args)
    evaluate(config)

