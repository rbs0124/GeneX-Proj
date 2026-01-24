# Colab v2.0 설정 가이드

## 🖥️ GPU 설정 (중요!)

### A100 GPU 사용 방법

**Colab Pro+ 구독 필요**: A100 GPU는 Colab Pro+ 구독자에게만 제공됩니다.

1. **런타임 유형 설정**
   - Colab 메뉴: `런타임` → `런타임 유형 변경`
   - 하드웨어 가속기: `GPU` 선택
   - GPU 유형: `A100` 선택 (Pro+에서만 가능)
   - 또는 `High-RAM` 옵션 선택 (A100 포함)

2. **GPU 확인 코드**
```python
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA 사용 가능: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU 이름: {torch.cuda.get_device_name(0)}")
    print(f"GPU 메모리: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
```

3. **배치 크기 조정**
   - **A100 80GB**: `BATCH_SIZE = 16` (기본값, `train_v2.py`에 설정됨)
   - **T4 16GB**: `BATCH_SIZE = 2` (메모리 부족 시 1로 줄이기)
   - **V100 16GB**: `BATCH_SIZE = 4` (메모리에 따라 조정)

### GPU별 권장 설정

| GPU 타입 | 배치 크기 | NUM_WORKERS | 메모리 |
|---------|----------|-------------|--------|
| A100 80GB | 16 | 4 | 충분 |
| V100 16GB | 4-8 | 2-4 | 보통 |
| T4 16GB | 2-4 | 2 | 제한적 |
| P100 16GB | 2 | 2 | 제한적 |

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

### 2-1. 체크포인트(가중치) 준비 (선택사항)
학습된 체크포인트를 사용하려면 다음 중 하나를 선택:

**옵션 A: 별도 폴더로 업로드 (권장)**
- 구글 드라이브에 `MyDrive/GeneX-Checkpoints/checkpoints_v2/` 폴더 생성
- 체크포인트 파일(`*.pt`) 업로드

**옵션 B: data.zip에 포함**
- `data.zip`에 `checkpoints_v2/` 폴더 추가
- 자세한 내용은 `COLAB_CHECKPOINT_GUIDE.md` 참고

### 3. Colab 스크립트 (수정된 버전)

**⚠️ 중요: 이 코드는 여러 셀로 나눠서 실행해야 합니다!**

**셀 분리 가이드**: `COLAB_CELL_DIVISION_GUIDE.md` 참고

**간단 요약:**
- 셀 1-2: 드라이브 연결, 프로젝트 다운로드, 데이터 준비
- 셀 3: 패키지 설치 → **런타임 재시작 필수**
- 셀 4-7: 설치 확인, 평가/학습 실행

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

# 3-1. 체크포인트 다운로드 (별도 폴더에 있을 경우)
checkpoints_source = '/content/drive/MyDrive/GeneX-Checkpoints/checkpoints_v2'
checkpoints_dest = '/content/GeneX-Proj/checkpoints_v2'

if os.path.exists(checkpoints_source) and not os.path.exists(checkpoints_dest):
    import shutil
    shutil.copytree(checkpoints_source, checkpoints_dest)
    print("✅ 체크포인트 다운로드 완료!")
    
    # 체크포인트 확인
    checkpoints = [f for f in os.listdir(checkpoints_dest) if f.endswith('.pt')]
    print(f"📦 사용 가능한 체크포인트: {len(checkpoints)}개")
    if checkpoints:
        print(f"  예시: {checkpoints[0]}")
elif os.path.exists(checkpoints_dest):
    print("✅ 체크포인트가 이미 존재합니다 (data.zip에 포함되었거나 이미 다운로드됨)")

# ========== [3단계] 패키지 설치 ==========
# ⚠️ 중요: 이 단계는 "새로운 런타임"에서 처음 실행해야 합니다!
# 
# 해결 방법:
# 1. 런타임 메뉴 → "런타임 다시 시작" 클릭 (모든 셀 실행 전)
# 2. 또는 "런타임 다시 시작 및 모두 실행" 클릭
# 3. 그 다음 이 셀부터 순서대로 실행

# 1. PyTorch CUDA 버전 설치 (버전 일관성 유지)
# CUDA 12.1용 PyTorch 2.5.1 설치
print("Installing PyTorch 2.5.1...")
!pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 2. NumPy 업그레이드 (의존성 충돌 해결)
print("Upgrading NumPy...")
!pip install "numpy>=2.0,<2.3.0" --upgrade

# 3. 나머지 패키지 설치
%cd /content/GeneX-Proj

print("Installing project dependencies...")
!pip install -r requirements.txt

# 4. 평가용 라이브러리 설치 (평가를 실행할 경우에만 필요)
print("Installing evaluation libraries...")
!pip install facenet-pytorch lpips

# 5. ⚠️ 여기서 반드시 런타임 재시작!
print("\n" + "="*60)
print("⚠️ IMPORTANT: Restart runtime now!")
print("런타임 메뉴 → 런타임 다시 시작")
print("="*60)
print("\n재시작 후 다음 셀부터 계속 실행하세요.")

# 6. 설치 확인 및 GPU 정보 (런타임 재시작 후 실행)
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA 사용 가능: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA 버전: {torch.version.cuda}")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU 이름: {gpu_name}")
    print(f"GPU 메모리: {gpu_memory:.2f} GB")
    
    # GPU 타입에 따른 배치 크기 권장
    if "A100" in gpu_name:
        print("✅ A100 GPU 감지됨 - 배치 크기 16 권장")
    elif "V100" in gpu_name:
        print("⚠️ V100 GPU - 배치 크기 4-8 권장")
    elif "T4" in gpu_name:
        print("⚠️ T4 GPU - 배치 크기 2-4 권장 (메모리 부족 시 1)")
    else:
        print("⚠️ 기타 GPU - 배치 크기 2 권장")

# ========== [4단계] 데이터셋 경로 확인 ==========
import os  # os는 여기서 한 번만 import

print("\n현재 디렉토리:", os.getcwd())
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

# ========== [5단계] 학습 또는 평가/추론 선택 ==========
# 체크포인트 확인 (os는 이미 [4단계]에서 import됨)
has_checkpoints = os.path.exists('checkpoints_v2') and len([f for f in os.listdir('checkpoints_v2') if f.endswith('.pt')]) > 0

if has_checkpoints:
    print("✅ 체크포인트가 발견되었습니다!")
    print("   학습을 건너뛰고 평가/추론을 진행할 수 있습니다.")
    print("\n📌 다음 단계 선택:")
    print("   A. 평가 실행 → [6단계]로 이동")
    print("   B. 추론 실행 → inference_v2.py 사용")
    print("   C. 새로 학습 → 아래 학습 코드 실행")
else:
    print("⚠️ 체크포인트가 없습니다.")
    print("   학습을 먼저 실행해야 합니다.")

# ========== [5-A] 학습 시작 (체크포인트가 없을 때만) ==========
# ⭐ v2 (S-space 학습)
# GPU 타입에 따라 배치 크기 조정:
# - A100: batch_size 16 (기본값)
# - V100: batch_size 4-8
# - T4: batch_size 2-4 (메모리 부족 시 1)

# A100 사용 시 (기본값 사용)
# !python train_v2.py --epochs 10

# T4/V100 사용 시 (배치 크기 조정)
# !python train_v2.py --epochs 10 --batch_size 4

# 또는 더 많은 옵션으로:
# !python train_v2.py --epochs 20 --batch_size 16 --lr 1e-4 --out_dir ./checkpoints_v2

# ========== [6단계] 평가 실행 (체크포인트가 있을 때) ==========
# 평가 실행 (100개 샘플만 테스트)
# 참고: facenet-pytorch와 lpips는 이미 [3단계]에서 설치되었습니다
!python evaluate_v2.py \
    --checkpoint ./checkpoints_v2/split_fusion_epoch_010.pt \
    --csv_path ./data/ff_database_map.csv \
    --out_dir ./output/eval_results \
    --limit 100

# 결과 확인 (os는 이미 import됨)
result_file = './output/eval_results/evaluation_results.txt'
if os.path.exists(result_file):
    with open(result_file, 'r', encoding='utf-8') as f:
        print(f.read())
```

## ⚠️ 주의사항

1. **브랜치 이름**: `COLAB2` → `sspace`로 변경됨
2. **학습 스크립트**: `train.py` → `train_v2.py`로 변경됨
3. **체크포인트 경로**: `./checkpoints_v2` (기본값)
4. **배치 크기**: v2는 기본값이 2 (메모리 사용량 고려)
5. **학습 단계**: 이미 체크포인트가 있으면 학습을 건너뛰고 평가/추론을 바로 실행할 수 있습니다

## 🔍 문제 해결

### 문제: 런타임 재시작 경고가 계속 뜸

**경고 메시지:**
```
WARNING: The following packages were previously imported in this runtime:
  [numpy,torch,torchgen]
You must restart the runtime in order to use newly installed versions.
```

**원인**: 패키지가 이미 메모리에 로드되어 있어서 새 버전이 적용되지 않음

**해결 방법:**

1. **새로운 런타임에서 시작** (가장 확실한 방법)
   - `런타임` → `런타임 다시 시작` 클릭
   - 그 다음 셀을 처음부터 순서대로 실행

2. **패키지 설치 후 반드시 재시작**
   - 패키지 설치 셀 실행
   - `런타임` → `런타임 다시 시작` 클릭
   - 다음 셀부터 계속 실행

3. **자세한 내용**: `COLAB_RUNTIME_RESTART_GUIDE.md` 참고

### 문제: 패키지 의존성 충돌

**에러 예시:**
```
torchaudio requires torch==2.5.1, but you have torch 2.2.2
numpy version conflicts
```

**해결 방법:**

```python
# 1. 런타임 재시작 (먼저!)
# 런타임 메뉴 → 런타임 다시 시작

# 2. PyTorch 일관된 버전 설치
!pip uninstall -y torch torchvision torchaudio
!pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 3. NumPy 업그레이드
!pip install "numpy>=2.0,<2.3.0"

# 4. 런타임 재시작 후 나머지 설치
# 자세한 내용은 COLAB_FIX_DEPENDENCIES.md 참고
```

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
- `--batch_size`를 줄이기 (A100: 16 → 8, T4: 2 → 1)
- GPU 메모리 확인: `torch.cuda.memory_allocated() / 1024**3`
- Colab Pro/Pro+ 사용 고려 (A100 사용 가능)

### 문제: A100 GPU가 할당되지 않음
- Colab Pro+ 구독 확인
- 런타임 유형에서 `A100` 또는 `High-RAM` 선택
- 런타임 재시작 후 다시 확인

