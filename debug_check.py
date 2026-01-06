# debug_check.py
import torch
from torchvision import transforms
from PIL import Image
import sys
import os
import matplotlib.pyplot as plt

# 경로 설정 (사용자 환경에 맞게 수정 필요)
sys.path.append('e4e') 
sys.path.append('stylegan2')

from models.psp import pSp
from stylegan2 import legacy
from argparse import Namespace

# ==========================================
# 1. 설정 (경로 확인 필수!)
# ==========================================
device = 'cuda' if torch.cuda.is_available() else 'cpu'
e4e_ckpt_path = './pretrained_models/e4e_ffhq_encode.pt' # 경로 확인!
stylegan_ckpt_path = './pretrained_models/ffhq.pkl'      # 경로 확인!

# 정렬 테스트로 생성된 이미지 경로를 넣습니다.
# 주의: 파일명(01142221.png)은 실제 폴더에 존재하는 파일 이름으로 확인 후 넣으세요!
test_image_path = './data/FF-Database-Aligned-Test/Asia/Afghanistan family/0/01142221.png'

# 정렬된 테스트 이미지가 없으면 CSV에서 찾기
if not os.path.exists(test_image_path):
    print(f"[경고] 정렬된 테스트 이미지를 찾을 수 없습니다: {test_image_path}")
    print("       CSV에서 경로를 찾는 중...")
    import pandas as pd
    if os.path.exists('./data/ff_database_map.csv'):
        df = pd.read_csv('./data/ff_database_map.csv')
        if len(df) > 0 and 'father_path' in df.columns:
            # 첫 번째 아빠 이미지 경로 사용
            test_image_path = df.iloc[0]['father_path']
            # 경로 정규화 (Windows -> Linux)
            test_image_path = test_image_path.replace('\\', '/')
            if not os.path.isabs(test_image_path) and not test_image_path.startswith('./'):
                test_image_path = './' + test_image_path
            if not os.path.exists(test_image_path):
                print(f"[경고] CSV의 경로가 존재하지 않습니다: {test_image_path}")
                test_image_path = None

if test_image_path is None or not os.path.exists(test_image_path):
    print("[오류] 테스트 이미지를 찾을 수 없습니다.")
    print("       다음 중 하나를 수행하세요:")
    print("       1. 정렬된 테스트 이미지 경로 확인 (data/FF-Database-Aligned-Test)")
    print("       2. data/ff_database_map.csv 파일 확인")
    print("       3. test_image_path 변수를 직접 수정하여 이미지 경로 지정")
    sys.exit(1)

# ==========================================
# 2. 모델 로드
# ==========================================
print("1. 모델 로딩 중...")
ckpt = torch.load(e4e_ckpt_path, map_location='cpu')
opts = ckpt['opts']
opts['checkpoint_path'] = e4e_ckpt_path
opts = Namespace(**opts)
e4e = pSp(opts).to(device).eval()

with open(stylegan_ckpt_path, 'rb') as f:
    G = legacy.load_network_pkl(f)['G_ema'].to(device).eval()

print("   [OK] 모델 로드 완료")

# ==========================================
# 3. 이미지 전처리 및 인코딩
# ==========================================
print(f"2. 이미지 처리 중: {test_image_path}")
trans = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

img_pil = Image.open(test_image_path).convert('RGB')
img_tensor = trans(img_pil).unsqueeze(0).to(device)

with torch.no_grad():
    # MLP 없이 바로 인코더 -> W+ -> 생성
    _, w_latent = e4e(img_tensor, randomize_noise=False, return_latents=True)
    
    # 생성 (MLP 없음! 순수 e4e 성능 확인)
    img_gen = G.synthesis(w_latent, noise_mode='const')

# ==========================================
# 4. 결과 저장 및 확인
# ==========================================
def tensor2im(var):
    var = var.cpu().detach().transpose(0, 2).transpose(0, 1).numpy()
    var = ((var + 1) / 2)
    var[var < 0] = 0
    var[var > 1] = 1
    var = var * 255
    return Image.fromarray(var.astype('uint8'))

result = tensor2im(img_gen[0])
result.save('debug_result.png')
print("3. 결과 저장 완료: debug_result.png")
print("="*50)
print("확인 방법:")
print("- debug_result.png가 '아빠 얼굴'입니까? -> MLP 문제 아님, e4e 정상")
print("- debug_result.png가 '안경 쓴 아주머니'입니까? -> e4e 인코더나 이미지 로딩 문제!")
print("="*50)

