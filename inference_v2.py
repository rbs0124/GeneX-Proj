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

import torch
from torchvision import transforms
from PIL import Image

sys.path.append("stylegan2")

from e4e.models.psp import pSp
from stylegan2 import legacy

from s_space import extract_s_code_from_ws, unflatten_s_code
from my_models_v2 import SplitFusionBlock, SplitSpec


class ConfigV2:
    E4E_CHECKPOINT_PATH = "./pretrained_models/e4e_ffhq_encode.pt"
    STYLEGAN2_CHECKPOINT_PATH = "./pretrained_models/ffhq.pkl"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    IMG_SIZE = 256


def load_models(cfg: ConfigV2):
    ckpt = torch.load(cfg.E4E_CHECKPOINT_PATH, map_location="cpu")
    opts = ckpt["opts"]
    opts["checkpoint_path"] = cfg.E4E_CHECKPOINT_PATH
    opts = argparse.Namespace(**opts)
    e4e_encoder = pSp(opts).to(cfg.DEVICE).eval()

    with open(cfg.STYLEGAN2_CHECKPOINT_PATH, "rb") as f:
        G = legacy.load_network_pkl(f)["G_ema"].to(cfg.DEVICE).eval()

    return e4e_encoder, G


def load_image(path: str, cfg: ConfigV2):
    img = Image.open(path).convert("RGB")
    tfm = transforms.Compose(
        [
            transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    x = tfm(img).unsqueeze(0).to(cfg.DEVICE)
    return x


def main():
    parser = argparse.ArgumentParser(description="GeneX v2.0 inference (W+ -> S -> SplitFusion)")
    parser.add_argument("--father_path", type=str, required=True)
    parser.add_argument("--mother_path", type=str, required=True)
    parser.add_argument("--dump_dir", type=str, required=True, help="S-code dump output directory")
    parser.add_argument("--out_image", type=str, default=None, help="생성된 자녀 이미지 저장 경로 (선택)")
    parser.add_argument("--sanity_recon_dir", type=str, default=None, help="부모 S-code로 재합성한 이미지 저장 폴더 (선택)")
    parser.add_argument("--split_coarse", type=str, default="0-4", help="coarse layer range (start-end_exclusive)")
    parser.add_argument("--split_medium", type=str, default="4-8", help="medium layer range (start-end_exclusive)")
    parser.add_argument("--split_fine", type=str, default="8-18", help="fine layer range (start-end_exclusive)")
    args = parser.parse_args()

    cfg = ConfigV2()
    os.makedirs(args.dump_dir, exist_ok=True)

    e4e, G = load_models(cfg)

    father = load_image(args.father_path, cfg)
    mother = load_image(args.mother_path, cfg)

    with torch.no_grad():
        _, w_f = e4e(father, randomize_noise=False, return_latents=True)  # [1, num_ws, 512]
        _, w_m = e4e(mother, randomize_noise=False, return_latents=True)

        s_f = extract_s_code_from_ws(G, w_f)
        s_m = extract_s_code_from_ws(G, w_m)

    # split spec 파싱
    def parse_range(s: str):
        a, b = s.split("-")
        return (int(a), int(b))

    split = SplitSpec(
        coarse_layers=parse_range(args.split_coarse),
        medium_layers=parse_range(args.split_medium),
        fine_layers=parse_range(args.split_fine),
    )

    fusion = SplitFusionBlock(s_dims=s_f.dims, split=split).to(cfg.DEVICE).eval()
    with torch.no_grad():
        s_child_flat = fusion(s_f.flat, s_m.flat)  # [1, D]

    # --- (NEW) Sanity Check: 부모 S-code 주입으로 재합성 ---
    # 성공하면, "S 추출 -> S 주입"이 일관되게 동작하는지 확인 가능
    if args.sanity_recon_dir is not None:
        os.makedirs(args.sanity_recon_dir, exist_ok=True)
        with torch.no_grad():
            father_recon = G.synthesis(ws=None, styles=s_f.per_layer, noise_mode="const")
            mother_recon = G.synthesis(ws=None, styles=s_m.per_layer, noise_mode="const")
            # [-1,1] -> [0,1]
            father_recon = (father_recon.clamp(-1, 1) + 1) / 2
            mother_recon = (mother_recon.clamp(-1, 1) + 1) / 2
            from torchvision.utils import save_image
            save_image(father_recon, os.path.join(args.sanity_recon_dir, "father_recon.png"))
            save_image(mother_recon, os.path.join(args.sanity_recon_dir, "mother_recon.png"))

    # --- (NEW) S_child 주입으로 자녀 이미지 생성 ---
    child_img = None
    if args.out_image is not None:
        s_child_list = unflatten_s_code(s_child_flat, s_f.dims)
        with torch.no_grad():
            child_img = G.synthesis(ws=None, styles=s_child_list, noise_mode="const")
            child_img = (child_img.clamp(-1, 1) + 1) / 2
            from torchvision.utils import save_image
            os.makedirs(os.path.dirname(args.out_image), exist_ok=True)
            save_image(child_img, args.out_image)

    # dump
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

    print("=" * 60)
    print("[OK] W+ -> S 추출 및 S-child 예측 완료")
    print(f"- dump: {os.path.join(args.dump_dir, 's_dump.pt')}")
    print(f"- num_s_layers: {len(s_f.dims)}")
    print(f"- s_flat_dim: {s_f.flat.shape[1]}")
    if args.sanity_recon_dir is not None:
        print(f"- sanity recon dir: {args.sanity_recon_dir}")
    if args.out_image is not None:
        print(f"- child image: {args.out_image}")
    print("=" * 60)


if __name__ == "__main__":
    main()


