# Colab v2.0 설정 가이드

## ✅ 실행 전 확인사항

### 1. 필수 파일 확인
다음 파일들이 `sspace` 브랜치에 포함되어 있는지 확인:
- ✅ `train_v2.py` - v2 학습 스크립트
- ✅ `inference_v2.py` - v2 추론 스크립트
- ✅ `my_models_v2.py` - 3-Split MLP 모델
- ✅ `s_space.py` - S-space 변환 유틸
- ✅ `my_dataloader.py` - 데이터 로더
- ✅ `stylegan2/training/networks.py` - S-code injection 패치 적용됨

### 2. data.zip 구조 확인
`/content/drive/MyDrive/data.zip`에 다음이 포함되어야 함:
```
data.zip
├── data/
│   └── ff_database_map.csv          # 데이터셋 맵 파일
├── pretrained_models/
│   ├── e4e_ffhq_encode.pt           # e4e 인코더
│   └── ffhq.pkl                     # StyleGAN2-ADA 모델
└── (기타 필요한 파일들)
```

### 3. Colab 스크립트 (수정된 버전)

```python
# ========== [1단계] 구글 드라이브 연결 ==========
from google.colab import drive
import os
drive.mount('/content/drive')

# 백업 폴더 생성
BACKUP_DIR = '/content/drive/MyDrive/GeneX-Proj-Backup'
os.makedirs(f'{BACKUP_DIR}/checkpoints_v2', exist_ok=True)

# ========== [2단계] 프로젝트 다운로드 ==========
import shutil
import getpass

# 1. 기존 폴더 정리
os.chdir('/content')
if os.path.exists('/content/GeneX-Proj'):
    shutil.rmtree('/content/GeneX-Proj')
    print("🧹 기존 프로젝트 폴더를 정리했습니다.")

# 2. GitHub 토큰 입력 및 코드 다운로드
print("\n🔐 [보안] GitHub Personal Access Token을 입력해주세요.")
git_token = getpass.getpass('GitHub Token 입력: ')

# ⭐ 변경: 브랜치 이름
user_name = "Youkwol"
repo_name = "GeneX-Proj"
branch_name = "sspace"  # ⬅️ COLAB2 → sspace로 변경
repo_url = f"https://{git_token}@github.com/{user_name}/{repo_name}.git"

print(f"\n⬇️ GitHub({branch_name} 브랜치)에서 코드를 받아옵니다...")
!git clone -b {branch_name} {repo_url}

# 3. 데이터셋 압축 해제
zip_path = "/content/drive/MyDrive/data.zip"
dest_path = "/content/GeneX-Proj"

print(f"\n📦 [데이터 준비] {zip_path} 압축을 풀어 프로젝트에 넣습니다...")

if os.path.exists(zip_path):
    if not os.path.exists(dest_path):
        os.makedirs(dest_path)
    !unzip -q "{zip_path}" -d "{dest_path}"
    print("✅ 데이터셋 및 모델 배치 완료!")
    
    os.chdir(dest_path)
    print(f"\n📍 현재 위치: {os.getcwd()}")
    print("📂 프로젝트 폴더 내용물:")
    !ls -F
    print("\n📂 pretrained_models 확인:")
    !ls -lh pretrained_models/
    print("\n📂 data 확인:")
    !ls -lh data/
else:
    print(f"🚨 오류: '{zip_path}' 파일이 드라이브에 없습니다.")

# ========== [3단계] 패키지 설치 ==========
# 1. PyTorch CUDA 버전 설치
!pip uninstall -y torch torchvision torchaudio
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2. 나머지 패키지 설치
%cd /content/GeneX-Proj
!git checkout sspace  # ⬅️ 브랜치 확인
!git pull origin sspace  # ⬅️ 최신 버전 받기
!pip install -r requirements.txt
!pip install lpips

# 3. 설치 확인
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA 사용 가능: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA 버전: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ========== [4단계] 데이터셋 경로 확인 ==========
%cd /content/GeneX-Proj
import os
print("현재 디렉토리:", os.getcwd())
print("data 폴더 존재:", os.path.exists('data'))
if os.path.exists('data'):
    print("data 폴더 내용:", os.listdir('data'))
    print("맵 파일 존재:", os.path.exists('data/ff_database_map.csv'))
    
# pretrained 모델 확인
print("\npretrained_models 폴더 존재:", os.path.exists('pretrained_models'))
if os.path.exists('pretrained_models'):
    print("pretrained_models 내용:", os.listdir('pretrained_models'))
    print("e4e 모델 존재:", os.path.exists('pretrained_models/e4e_ffhq_encode.pt'))
    print("StyleGAN 모델 존재:", os.path.exists('pretrained_models/ffhq.pkl'))

# ========== [5단계] 학습 시작 ==========
%cd /content/GeneX-Proj

# ⭐ v2 (S-space 학습)
!python train_v2.py --epochs 10 --batch_size 2

# 또는 더 많은 옵션으로:
# !python train_v2.py --epochs 20 --batch_size 2 --lr 1e-4 --out_dir ./checkpoints_v2
```

## ⚠️ 주의사항

1. **브랜치 이름**: `COLAB2` → `sspace`로 변경됨
2. **학습 스크립트**: `train.py` → `train_v2.py`로 변경됨
3. **체크포인트 경로**: `./checkpoints_v2` (기본값)
4. **배치 크기**: v2는 기본값이 2 (메모리 사용량 고려)

## 🔍 문제 해결

### 문제: 모델 파일을 찾을 수 없음
```python
# 경로 확인
import os
print(os.path.exists('./pretrained_models/e4e_ffhq_encode.pt'))
print(os.path.exists('./pretrained_models/ffhq.pkl'))
```

### 문제: 데이터셋을 찾을 수 없음
```python
# CSV 파일 확인
import pandas as pd
df = pd.read_csv('./data/ff_database_map.csv')
print(f"데이터셋 크기: {len(df)}")
print(df.head())
```

### 문제: CUDA out of memory
- `--batch_size`를 1로 줄이기
- Colab Pro/Pro+ 사용 고려

