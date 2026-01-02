# Google Colab A100 GPU에서 학습하기 - 완전 가이드

이 가이드는 Google Colab의 A100 GPU를 사용하여 GeneX-Proj 모델을 학습하는 방법을 단계별로 설명합니다.

## 📋 사전 준비사항

1. **Google Colab Pro/Pro+ 구독** (A100 GPU 사용을 위해)
2. **GitHub 저장소 URL** (또는 Google Drive에 업로드된 프로젝트)
3. **사전 학습 모델 파일**:
   - `e4e_ffhq_encode.pt`
   - `ffhq.pkl`
4. **데이터셋**: `ff_database_map.csv` 및 이미지 파일들

---

## 🚀 1단계: 코랩 노트북 초기 설정

### 셀 1: 환경 설정 및 Drive 마운트

```python
# Google Drive 마운트 (데이터셋/모델 저장용)
from google.colab import drive
drive.mount('/content/drive')

# 작업 디렉토리 확인
import os
print(f"현재 디렉토리: {os.getcwd()}")
```

### 셀 2: 프로젝트 클론 또는 업로드

**방법 A-1: Public GitHub 리포지토리 클론 (가장 간단)**
```python
# Public 리포지토리인 경우 (인증 불필요)
!git clone https://github.com/YourUsername/GeneX-Proj.git
%cd GeneX-Proj
```

**방법 A-2: Private GitHub 리포지토리 클론 (인증 필요)**
```python
# Private 리포지토리인 경우 Personal Access Token 사용
# 1. GitHub에서 Personal Access Token 생성:
#    Settings → Developer settings → Personal access tokens → Generate new token
#    권한: repo (전체 리포지토리 접근)

# 2. 토큰을 사용하여 클론
import getpass
token = getpass.getpass('GitHub Personal Access Token: ')
!git clone https://{token}@github.com/YourUsername/GeneX-Proj.git
%cd GeneX-Proj

# 또는 토큰을 직접 입력 (보안상 권장하지 않음)
# !git clone https://YOUR_TOKEN@github.com/YourUsername/GeneX-Proj.git
```

**방법 A-3: SSH 키 사용 (Private 리포지토리)**
```python
# SSH 키 설정 (한 번만 설정)
from google.colab import drive
drive.mount('/content/drive')

# SSH 키를 Drive에 저장한 경우
!mkdir -p ~/.ssh
!cp /content/drive/MyDrive/.ssh/id_rsa ~/.ssh/
!chmod 600 ~/.ssh/id_rsa
!ssh-keyscan github.com >> ~/.ssh/known_hosts

# SSH로 클론
!git clone git@github.com:YourUsername/GeneX-Proj.git
%cd GeneX-Proj
```

**방법 B: Google Drive에서 복사 (Private 리포지토리 대안)**
```python
# Drive에 업로드된 프로젝트 복사 (가장 안전)
!cp -r /content/drive/MyDrive/GeneX-Proj /content/
%cd /content/GeneX-Proj
```

### 셀 3: 의존성 설치

```python
# 프로젝트 폴더로 이동
%cd /content/GeneX-Proj

# requirements.txt에서 모든 패키지 설치
!pip install -r requirements.txt

# 또는 개별 설치 (requirements.txt가 없을 경우)
# !pip install lpips==0.1.4
# !pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
# !pip install tqdm pandas pillow numpy scipy matplotlib

# 설치 확인
import torch
import lpips
print(f"PyTorch 버전: {torch.__version__}")
print(f"CUDA 사용 가능: {torch.cuda.is_available()}")
print(f"LPIPS 설치 확인: {lpips.__version__}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU 메모리: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
```

---

## ⚙️ 2단계: colab_config.py 설정

### colab_config.py 파일 확인 및 수정

```python
# colab_config.py 파일 읽기
!cat colab_config.py
```

**필요한 수정사항:**

```python
# colab_config.py

# 방법 1: 코랩 파일 시스템 사용 (세션 종료 시 삭제됨)
BASE_PATH = '/content'

# 방법 2: Google Drive 사용 (영구 저장, 권장)
BASE_PATH = '/content/drive/MyDrive'

# 프로젝트 경로
PROJECT_PATH = f'{BASE_PATH}/GeneX-Proj'

# 데이터셋 경로
DATASET_MAP_PATH = f'{PROJECT_PATH}/data/ff_database_map.csv'

# 사전 학습 모델 경로
E4E_CHECKPOINT_PATH = f'{PROJECT_PATH}/pretrained_models/e4e_ffhq_encode.pt'
STYLEGAN2_CHECKPOINT_PATH = f'{PROJECT_PATH}/pretrained_models/ffhq.pkl'

# 출력 경로 (Drive 사용 권장 - 영구 저장)
OUTPUT_DIR = f'{PROJECT_PATH}/checkpoints'
SAMPLE_DIR = f'{PROJECT_PATH}/generated_samples'
LOG_DIR = f'{PROJECT_PATH}/logs'

# A100 GPU 최적화 설정
BATCH_SIZE = 16  # A100 40GB: 16~32 가능
NUM_WORKERS = 8  # Linux 환경: 8~16 가능
```

**파일 수정 방법:**
```python
# colab_config.py 직접 수정
with open('colab_config.py', 'r') as f:
    content = f.read()

# BASE_PATH 변경 (필요시)
content = content.replace("BASE_PATH = '/content'", "BASE_PATH = '/content/drive/MyDrive'")

with open('colab_config.py', 'w') as f:
    f.write(content)
```

---

## 📁 3단계: 데이터셋 및 모델 준비

### 3.1 사전 학습 모델 업로드

**방법 A: Google Drive에 업로드 후 복사**
```python
# Drive에 업로드된 모델 복사
!mkdir -p pretrained_models
!cp /content/drive/MyDrive/pretrained_models/e4e_ffhq_encode.pt pretrained_models/
!cp /content/drive/MyDrive/pretrained_models/ffhq.pkl pretrained_models/

# 확인
!ls -lh pretrained_models/
```

**방법 B: 직접 업로드**
```python
# 코랩 파일 업로드 기능 사용
from google.colab import files
# files.upload()  # 수동으로 파일 선택
```

### 3.2 데이터셋 준비

**CSV 파일 경로 수정 (Windows → Linux)**
```python
import pandas as pd

# CSV 파일 읽기
df = pd.read_csv('data/ff_database_map.csv')

# Windows 경로를 Linux 경로로 변환
df['father_path'] = df['father_path'].str.replace('\\', '/')
df['mother_path'] = df['mother_path'].str.replace('\\', '/')
df['child_path'] = df['child_path'].str.replace('\\', '/')

# 절대 경로로 변환 (필요시)
BASE_PATH = '/content/drive/MyDrive'  # 또는 '/content'
df['father_path'] = df['father_path'].str.replace('./', f'{BASE_PATH}/GeneX-Proj/')
df['mother_path'] = df['mother_path'].str.replace('./', f'{BASE_PATH}/GeneX-Proj/')
df['child_path'] = df['child_path'].str.replace('./', f'{BASE_PATH}/GeneX-Proj/')

# 저장
df.to_csv('data/ff_database_map.csv', index=False)
print(f"CSV 파일 수정 완료: {len(df)}개 샘플")
```

**데이터셋 이미지 확인**
```python
# 샘플 경로 확인
print("첫 번째 샘플:")
print(f"아버지: {df['father_path'].iloc[0]}")
print(f"어머니: {df['mother_path'].iloc[0]}")
print(f"자녀: {df['child_path'].iloc[0]}")

# 파일 존재 확인
import os
sample_path = df['father_path'].iloc[0]
if os.path.exists(sample_path):
    print(f"[OK] 파일 존재: {sample_path}")
else:
    print(f"[ERROR] 파일 없음: {sample_path}")
```

---

## 🎯 4단계: 학습 시작

### 4.1 학습 설정 확인

```python
# weight_config.py 확인 (손실 가중치)
!cat weight_config.py

# colab_config.py 확인
!cat colab_config.py
```

### 4.2 학습 시작

**기본 학습 (자동 재개 포함)**
```python
!python train.py
```

**특정 체크포인트에서 재개**
```python
# train.py에서 RESUME_FROM 설정 확인 후 실행
# 또는 직접 체크포인트 경로 지정
!python train.py --resume_from /content/drive/MyDrive/GeneX-Proj/checkpoints/mlp_phase1_epoch_10.pt
```

### 4.3 학습 모니터링

**실시간 로그 확인**
```python
# 로그 파일 실시간 확인
!tail -f logs/phase1_history.json

# 또는 Python으로 확인
import json
with open('logs/phase1_history.json', 'r') as f:
    history = json.load(f)
    print(f"현재 Epoch: {len(history['train_loss'])}")
    print(f"최근 Train Loss: {history['train_loss'][-1]:.4f}")
    print(f"최근 Val Loss: {history['val_loss'][-1]:.4f}")
```

**생성된 샘플 확인**
```python
from IPython.display import Image, display
import glob

# 최신 샘플 이미지 표시
sample_files = sorted(glob.glob('generated_samples/epoch_*.png'))
if sample_files:
    latest = sample_files[-1]
    print(f"최신 샘플: {latest}")
    display(Image(latest))
```

---

## 💾 5단계: 체크포인트 백업

### 자동 백업 설정

코랩 세션은 종료되면 파일이 삭제되므로, 주기적으로 Google Drive에 백업해야 합니다.

**방법 A: colab_config.py에서 출력 경로를 Drive로 설정 (권장)**
```python
# colab_config.py 수정
OUTPUT_DIR = f'/content/drive/MyDrive/GeneX-Proj/checkpoints'
SAMPLE_DIR = f'/content/drive/MyDrive/GeneX-Proj/generated_samples'
LOG_DIR = f'/content/drive/MyDrive/GeneX-Proj/logs'
```

**방법 B: 학습 중간에 수동 백업**
```python
# 주기적으로 실행 (예: 5 epoch마다)
import shutil
import datetime

backup_dir = f'/content/drive/MyDrive/GeneX-Proj/backups/{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'
os.makedirs(backup_dir, exist_ok=True)

# 체크포인트 백업
shutil.copytree('checkpoints', f'{backup_dir}/checkpoints', dirs_exist_ok=True)
shutil.copytree('logs', f'{backup_dir}/logs', dirs_exist_ok=True)
shutil.copytree('generated_samples', f'{backup_dir}/generated_samples', dirs_exist_ok=True)

print(f"[OK] 백업 완료: {backup_dir}")
```

---

## 🔧 6단계: 문제 해결

### GPU 메모리 부족 오류

```python
# colab_config.py에서 배치 크기 줄이기
BATCH_SIZE = 8  # 16 → 8로 감소
NUM_WORKERS = 4  # 8 → 4로 감소
```

### 경로 오류

```python
# 경로 확인 스크립트
import os

paths_to_check = [
    'data/ff_database_map.csv',
    'pretrained_models/e4e_ffhq_encode.pt',
    'pretrained_models/ffhq.pkl',
    'checkpoints',
]

for path in paths_to_check:
    exists = os.path.exists(path)
    status = "[OK]" if exists else "[ERROR]"
    print(f"{status} {path}")
```

### 데이터셋 로드 오류

```python
# CSV 파일 검증
import pandas as pd

df = pd.read_csv('data/ff_database_map.csv')
print(f"총 샘플 수: {len(df)}")

# 파일 존재 확인
missing = []
for idx, row in df.head(10).iterrows():  # 처음 10개만 확인
    for col in ['father_path', 'mother_path', 'child_path']:
        if not os.path.exists(row[col]):
            missing.append((idx, col, row[col]))

if missing:
    print(f"[WARN] {len(missing)}개 파일 누락")
    for idx, col, path in missing[:5]:
        print(f"  - {col}: {path}")
else:
    print("[OK] 샘플 파일 모두 존재")
```

---

## 📊 7단계: 학습 완료 후 평가

### 평가 실행

```python
# 전체 데이터셋 평가
!python evaluation.py

# 단일 이미지 평가
!python evaluate_single.py \
  --father_path /path/to/father.jpg \
  --mother_path /path/to/mother.jpg \
  --child_path /path/to/child.jpg
```

### 결과 확인

```python
# 평가 결과 읽기
import json

with open('logs/eval_results.json', 'r') as f:
    results = json.load(f)

print("평가 결과:")
print(f"FID Score: {results['fid_score']:.4f}")
print(f"Identity Similarity: {results['identity_similarity']:.4f}")
print(f"LPIPS Score: {results['lpips_score']:.4f}")
```

---

## 🎉 완전한 시작 스크립트

코랩 노트북 첫 셀에 다음을 복사하여 사용:

```python
# ============================================
# GeneX-Proj - Colab 학습 환경 설정
# ============================================

# 1. Drive 마운트
from google.colab import drive
drive.mount('/content/drive')

# 2. 프로젝트 클론
import os
if not os.path.exists('/content/GeneX-Proj'):
    !git clone https://github.com/YourUsername/GeneX-Proj.git
%cd GeneX-Proj

# 3. 의존성 설치
!pip install -q lpips
!pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu118
!pip install -q tqdm pandas pillow

# 4. GPU 확인
import torch
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"CUDA 사용 가능: {torch.cuda.is_available()}")

# 5. colab_config.py 확인
print("\n[INFO] colab_config.py 설정 확인:")
!cat colab_config.py | grep -E "BASE_PATH|BATCH_SIZE|NUM_WORKERS"

# 6. 경로 확인
print("\n[INFO] 필수 파일 확인:")
paths = [
    'data/ff_database_map.csv',
    'pretrained_models/e4e_ffhq_encode.pt',
    'pretrained_models/ffhq.pkl',
]
for path in paths:
    status = "[OK]" if os.path.exists(path) else "[ERROR]"
    print(f"{status} {path}")

print("\n[OK] 환경 설정 완료! 이제 학습을 시작할 수 있습니다.")
print("학습 시작: !python train.py")
```

---

## 📝 체크리스트

학습 시작 전 확인사항:

- [ ] Google Colab Pro/Pro+ 구독 (A100 GPU)
- [ ] Google Drive 마운트 완료
- [ ] 프로젝트 클론/업로드 완료
- [ ] 의존성 설치 완료
- [ ] `colab_config.py` 경로 설정 완료
- [ ] 사전 학습 모델 업로드 완료
- [ ] 데이터셋 CSV 경로 수정 완료 (Windows → Linux)
- [ ] 데이터셋 이미지 파일 존재 확인
- [ ] `weight_config.py` 가중치 설정 확인
- [ ] 출력 경로 Drive 설정 (영구 저장)

---

## 💡 팁

1. **세션 유지**: 코랩 세션은 90분 비활성 시 종료됩니다. 주기적으로 체크포인트를 Drive에 백업하세요.

2. **A100 GPU 할당**: 런타임 → 런타임 유형 변경 → GPU → A100 선택

3. **학습 재개**: `train.py`는 자동으로 최신 체크포인트를 찾아 재개합니다 (`RESUME_FROM = 'auto'`).

4. **배치 크기 조정**: A100 40GB는 배치 크기 16~32까지 가능하지만, 메모리 오류 시 8로 줄이세요.

5. **로그 모니터링**: 별도 셀에서 `!tail -f logs/phase1_history.json`로 실시간 모니터링 가능합니다.

---

이제 `!python train.py`로 학습을 시작할 수 있습니다! 🚀

