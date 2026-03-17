import os
import argparse

import torch
import torchvision.utils as vutils
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

from stylegan2 import legacy
from stylegan2.training.networks import Generator
from e4e.models.psp import pSp
from s_space import extract_s_code_from_ws


class EvalConfig:
    """
    GeneX에서 사용하던 동일한 사전학습 가중치 경로를 사용합니다.
    """

    E4E_CKPT = "./pretrained_models/e4e_ffhq_encode.pt"
    STYLEGAN_CKPT = "./pretrained_models/ffhq.pkl"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    IMG_SIZE = 256


def load_baseline_models(device: torch.device):
    """
    GeneX 평가 스크립트(evaluate_v2.py)와 동일한 방식으로
    e4e 인코더와 수정된 StyleGAN2 Generator를 로드합니다.
    """
    print("[1/2] 베이스라인용 e4e / StyleGAN2 로딩 중...")

    # 1. e4e Encoder
    print("  - Loading e4e encoder...")
    ckpt = torch.load(EvalConfig.E4E_CKPT, map_location="cpu")
    opts = ckpt["opts"]
    opts["checkpoint_path"] = EvalConfig.E4E_CKPT
    opts = argparse.Namespace(**opts)
    e4e = pSp(opts).to(device).eval()

    # 2. StyleGAN2 Generator (수정된 networks.py 구조 사용)
    print("  - Loading StyleGAN2 generator backbone...")
    with open(EvalConfig.STYLEGAN_CKPT, "rb") as f:
        old_G = legacy.load_network_pkl(f)["G_ema"].to(device)

    print("  - Constructing local Generator from stylegan2.training.networks.Generator...")
    new_G = Generator(
        z_dim=old_G.z_dim,
        c_dim=old_G.c_dim,
        w_dim=old_G.w_dim,
        img_resolution=old_G.img_resolution,
        img_channels=old_G.img_channels,
    ).to(device).eval()
    new_G.load_state_dict(old_G.state_dict())
    del old_G
    print("  - [OK] Weights transferred to the modified Generator!")

    print("[OK] 모델 로딩 완료.")
    return e4e, new_G


def group_s_code_by_blocks(G, s_code_per_layer):
    """
    GeneX 평가 코드에서 사용하던 helper와 동일한 역할.
    현재 구현에서는 per-layer 리스트를 그대로 Generator에 전달합니다.
    """
    return s_code_per_layer


@torch.no_grad()
def generate_kinstyle_proxy(
    img_father: torch.Tensor,
    img_mother: torch.Tensor,
    *,
    e4e_encoder,
    stylegan_generator,
    alpha: float = 0.5,
):
    """
    KinStyle 논문의 기본 아이디어를 모방한 단순 S-space 선형 보간 베이스라인.
    - GeneX의 Fusion MLP 없이, 부모 S-code를 전 레이어에 걸쳐 alpha 비율로 섞습니다.
    """
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha는 [0,1] 범위여야 합니다. 현재: {alpha}")

    e4e_encoder.eval()
    stylegan_generator.eval()

    # e4e는 (image, randomize_noise=False, return_latents=True)로 호출해야 W+를 반환
    _, w_father = e4e_encoder(img_father, randomize_noise=False, return_latents=True)
    _, w_mother = e4e_encoder(img_mother, randomize_noise=False, return_latents=True)

    # GeneX에서 쓰는 방식과 동일하게 W+ -> S-space per-layer 코드 추출
    s_father = extract_s_code_from_ws(stylegan_generator, w_father)
    s_mother = extract_s_code_from_ws(stylegan_generator, w_mother)

    if len(s_father.per_layer) != len(s_mother.per_layer):
        raise ValueError(
            f"S-space 레이어 수 불일치: father={len(s_father.per_layer)}, mother={len(s_mother.per_layer)}"
        )

    s_child_list = []
    for sf, sm in zip(s_father.per_layer, s_mother.per_layer):
        if sf.shape != sm.shape:
            raise ValueError(f"S-space 레이어 shape 불일치: {tuple(sf.shape)} vs {tuple(sm.shape)}")
        s_child = alpha * sf + (1.0 - alpha) * sm
        s_child_list.append(s_child)

    # GeneX에서와 동일하게 styles 인자로 S-space를 넣어 synthesis 호출
    s_grouped = group_s_code_by_blocks(stylegan_generator, s_child_list)
    child_img = stylegan_generator.synthesis(ws=None, styles=s_grouped, noise_mode="const")

    return child_img


def build_transform():
    return transforms.Compose(
        [
            transforms.Resize((EvalConfig.IMG_SIZE, EvalConfig.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )


def run_baseline_from_csv(
    csv_path: str,
    out_dir: str = "./output/kinstyle_baseline_results",
    data_root: str = ".",
    limit: int = 0,
    alpha: float = 0.5,
):
    """
    evaluate_v2.py와 동일한 CSV(예: validation_aligned_map_v2.csv)를 읽어서
    KinStyle-style 베이스라인 이미지를 한 쌍당 1장씩 생성/저장합니다.
    """
    device = EvalConfig.DEVICE
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다: {csv_path}")

    print(f"[0/2] CSV 로드: {csv_path}")
    import pandas as pd

    df = pd.read_csv(csv_path)
    total_samples = len(df)

    if limit > 0:
        df = df.head(limit)
        print(f"  - [INFO] 샘플 수 제한: {limit}개 (전체: {total_samples}개)")
    else:
        print(f"  - [INFO] 전체 샘플 사용: {total_samples}개")

    print(f"[OK] 유효한 CSV 로드 완료: {len(df)}개 샘플")

    print("\n[1/2] 모델 로딩 시작")
    e4e, G = load_baseline_models(device)

    transform = build_transform()

    print("\n[2/2] 베이스라인 이미지 생성 시작...")
    num_saved = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Baseline Generating"):
        f_path = row["father_path"]
        m_path = row["mother_path"]

        # evaluate_v2.py와 동일한 경로 보정 로직
        if f_path.startswith("./"):
            f_path = f_path[2:]
        if m_path.startswith("./"):
            m_path = m_path[2:]

        f_path = os.path.join(data_root, f_path) if data_root != "." else f_path
        m_path = os.path.join(data_root, m_path) if data_root != "." else m_path

        f_path = f_path.replace("\\", "/")
        m_path = m_path.replace("\\", "/")

        if not os.path.exists(f_path) or not os.path.exists(m_path):
            print(f"  ⚠️  파일을 찾을 수 없어 스킵: {f_path} 또는 {m_path}")
            continue

        try:
            img_f = transform(Image.open(f_path).convert("RGB")).unsqueeze(0).to(device)
            img_m = transform(Image.open(m_path).convert("RGB")).unsqueeze(0).to(device)
        except Exception as e:
            print(f"  ⚠️  이미지 로드 실패 (스킵): {e}")
            continue

        child = generate_kinstyle_proxy(
            img_father=img_f,
            img_mother=img_m,
            e4e_encoder=e4e,
            stylegan_generator=G,
            alpha=alpha,
        )

        # 배치 형태라면 1장만 사용 (입력은 B=1)
        if child.dim() == 4 and child.shape[0] >= 1:
            child_to_save = child[0]
        else:
            child_to_save = child

        save_name = f"baseline_child_{idx:04d}.png"
        save_path = os.path.join(out_dir, save_name)

        # torchvision 최신 버전에서는 `range` 대신 `value_range` 인자를 사용
        vutils.save_image(child_to_save, save_path, normalize=True, value_range=(-1, 1))
        num_saved += 1

    print(f"\n✅ 완료! '{out_dir}' 폴더에 총 {num_saved}장의 베이스라인 이미지가 저장되었습니다.")
    print("   (CSV 행 수와 동일하게 한 쌍당 1장씩 생성되었다고 보면 됩니다.)")


def main():
    parser = argparse.ArgumentParser(
        description="KinStyle-style S-space 선형 보간 베이스라인 생성 스크립트 (GeneX 파이프라인 호환)",
    )
    parser.add_argument(
        "--csv_path",
        type=str,
        default="./data/validation_aligned_map_v2.csv",
        help="부모-자녀 매핑 CSV 경로 (evaluate_v2.py에서 사용하던 파일과 동일)",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=".",
        help="CSV 내 이미지 경로의 루트 디렉토리 (기본: 현재 디렉토리)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="./output/kinstyle_baseline_results",
        help="생성된 베이스라인 자녀 이미지 저장 폴더",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="테스트용으로 일부 샘플만 사용할 경우 개수 (0이면 전체 사용)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="부모 S-space를 섞는 비율 (0.0=전부 어머니, 1.0=전부 아버지)",
    )

    args = parser.parse_args()

    run_baseline_from_csv(
        csv_path=args.csv_path,
        out_dir=args.out_dir,
        data_root=args.data_root,
        limit=args.limit,
        alpha=args.alpha,
    )


if __name__ == "__main__":
    main()