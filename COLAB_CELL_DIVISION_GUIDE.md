# Colab 셀 분리 가이드

## 📋 개요

`COLAB_V2_SETUP.md`의 코드를 Colab에서 실행할 때, **여러 셀로 나눠서 실행**하는 것이 좋습니다. 이렇게 하면:
- 런타임 재시작이 필요한 부분을 명확히 구분
- 에러 발생 시 어느 부분에서 문제가 생겼는지 쉽게 파악
- 필요한 부분만 다시 실행 가능

## 🎯 권장 셀 분리 방법

### 셀 1: 드라이브 연결 및 프로젝트 다운로드

```python
# ========== [셀 1] 구글 드라이브 연결 ==========
from google.colab import drive
import os
drive.mount('/content/drive')

# 백업 폴더 생성
BACKUP_DIR = '/content/drive/MyDrive/GeneX-Proj-Backup'
os.makedirs(f'{BACKUP_DIR}/checkpoints_v2', exist_ok=True)

# ========== [셀 1-2] 프로젝트 다운로드 ==========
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

user_name = "Youkwol"
repo_name = "GeneX-Proj"
branch_name = "sspace"
repo_url = f"https://{git_token}@github.com/{user_name}/{repo_name}.git"

print(f"\n⬇️ GitHub({branch_name} 브랜치)에서 코드를 받아옵니다...")
!git clone -b {branch_name} {repo_url}
```

### 셀 2: 데이터 및 체크포인트 다운로드

```python
# ========== [셀 2] 데이터셋 압축 해제 ==========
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

# ========== [셀 2-2] 체크포인트 다운로드 ==========
checkpoints_source = '/content/drive/MyDrive/GeneX-Checkpoints/checkpoints_v2'
checkpoints_dest = '/content/GeneX-Proj/checkpoints_v2'

if os.path.exists(checkpoints_source) and not os.path.exists(checkpoints_dest):
    import shutil
    shutil.copytree(checkpoints_source, checkpoints_dest)
    print("✅ 체크포인트 다운로드 완료!")
    
    checkpoints = [f for f in os.listdir(checkpoints_dest) if f.endswith('.pt')]
    print(f"📦 사용 가능한 체크포인트: {len(checkpoints)}개")
    if checkpoints:
        print(f"  예시: {checkpoints[0]}")
elif os.path.exists(checkpoints_dest):
    print("✅ 체크포인트가 이미 존재합니다")
```

### 셀 3: 패키지 설치 (런타임 재시작 전)

```python
# ========== [셀 3] 패키지 설치 ==========
# ⚠️ 중요: 이 셀 실행 후 런타임을 재시작해야 합니다!

# 1. PyTorch CUDA 버전 설치
print("Installing PyTorch 2.5.1...")
!pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 2. NumPy 업그레이드
print("Upgrading NumPy...")
!pip install "numpy>=2.0,<2.3.0" --upgrade

# 3. 나머지 패키지 설치
%cd /content/GeneX-Proj
print("Installing project dependencies...")
!pip install -r requirements.txt

# 4. 평가용 라이브러리 설치
print("Installing evaluation libraries...")
!pip install facenet-pytorch lpips

# 5. ⚠️ 여기서 반드시 런타임 재시작!
print("\n" + "="*60)
print("⚠️ IMPORTANT: Restart runtime now!")
print("런타임 메뉴 → 런타임 다시 시작")
print("="*60)
```

**⚠️ 여기서 런타임 재시작!**

### 셀 4: 설치 확인 (런타임 재시작 후)

```python
# ========== [셀 4] 설치 확인 (런타임 재시작 후 실행) ==========
import torch
import numpy as np

print("="*60)
print("Package Installation Check")
print("="*60)
print(f"PyTorch: {torch.__version__}")
print(f"NumPy: {np.__version__}")
print(f"CUDA 사용 가능: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA 버전: {torch.version.cuda}")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU 이름: {gpu_name}")
    print(f"GPU 메모리: {gpu_memory:.2f} GB")
    
    if "A100" in gpu_name:
        print("✅ A100 GPU 감지됨 - 배치 크기 16 권장")
    elif "V100" in gpu_name:
        print("⚠️ V100 GPU - 배치 크기 4-8 권장")
    elif "T4" in gpu_name:
        print("⚠️ T4 GPU - 배치 크기 2-4 권장")
    else:
        print("⚠️ 기타 GPU - 배치 크기 2 권장")

print("="*60)
print("✅ 패키지 설치 완료!")
print("="*60)
```

### 셀 5: 데이터셋 경로 확인

```python
# ========== [셀 5] 데이터셋 경로 확인 ==========
import os
%cd /content/GeneX-Proj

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
```

### 셀 6: 체크포인트 확인 및 선택

```python
# ========== [셀 6] 체크포인트 확인 ==========
has_checkpoints = os.path.exists('checkpoints_v2') and len([f for f in os.listdir('checkpoints_v2') if f.endswith('.pt')]) > 0

if has_checkpoints:
    print("✅ 체크포인트가 발견되었습니다!")
    print("   학습을 건너뛰고 평가/추론을 진행할 수 있습니다.")
    print("\n📌 다음 단계 선택:")
    print("   A. 평가 실행 → 셀 7로 이동")
    print("   B. 추론 실행 → inference_v2.py 사용")
    print("   C. 새로 학습 → 셀 6-A로 이동")
else:
    print("⚠️ 체크포인트가 없습니다.")
    print("   학습을 먼저 실행해야 합니다.")
```

### 셀 6-A: 학습 실행 (선택사항)

```python
# ========== [셀 6-A] 학습 시작 (체크포인트가 없을 때만) ==========
# GPU 타입에 따라 배치 크기 조정:
# - A100: batch_size 16 (기본값)
# - V100: batch_size 4-8
# - T4: batch_size 2-4 (메모리 부족 시 1)

# A100 사용 시
!python train_v2.py --epochs 10

# T4/V100 사용 시 (배치 크기 조정)
# !python train_v2.py --epochs 10 --batch_size 4
```

### 셀 7: 평가 실행 (선택사항)

```python
# ========== [셀 7] 평가 실행 ==========
# 참고: facenet-pytorch와 lpips는 이미 [셀 3]에서 설치되었습니다

!python evaluate_v2.py \
    --checkpoint ./checkpoints_v2/split_fusion_epoch_010.pt \
    --csv_path ./data/ff_database_map.csv \
    --out_dir ./output/eval_results \
    --limit 100

# 결과 확인
result_file = './output/eval_results/evaluation_results.txt'
if os.path.exists(result_file):
    with open(result_file, 'r', encoding='utf-8') as f:
        print(f.read())
```

## 📊 셀 분리 요약

| 셀 번호 | 내용 | 런타임 재시작 필요? |
|---------|------|-------------------|
| 셀 1 | 드라이브 연결, 프로젝트 다운로드 | ❌ |
| 셀 2 | 데이터 및 체크포인트 다운로드 | ❌ |
| 셀 3 | 패키지 설치 | ✅ **재시작 필수** |
| 셀 4 | 설치 확인 | ❌ (재시작 후 실행) |
| 셀 5 | 데이터셋 경로 확인 | ❌ |
| 셀 6 | 체크포인트 확인 | ❌ |
| 셀 6-A | 학습 실행 (선택) | ❌ |
| 셀 7 | 평가 실행 (선택) | ❌ |

## 🎯 실행 순서

1. **셀 1 실행** → 드라이브 연결 및 프로젝트 다운로드
2. **셀 2 실행** → 데이터 및 체크포인트 다운로드
3. **셀 3 실행** → 패키지 설치
4. **⚠️ 런타임 재시작** → `런타임` → `런타임 다시 시작`
5. **셀 4 실행** → 설치 확인
6. **셀 5 실행** → 데이터셋 확인
7. **셀 6 실행** → 체크포인트 확인
8. **셀 6-A 또는 셀 7 실행** → 학습 또는 평가

## 💡 팁

### 팁 1: "런타임 다시 시작 및 모두 실행" 사용

셀 3 실행 후:
```
런타임 메뉴 → 런타임 다시 시작 및 모두 실행
```

이렇게 하면 자동으로 모든 셀이 순서대로 실행됩니다.

### 팁 2: 필요한 셀만 실행

- 평가만 하려면: 셀 1~7만 실행
- 학습만 하려면: 셀 1~6, 6-A만 실행
- 추론만 하려면: 셀 1~6만 실행 후 `inference_v2.py` 직접 실행

### 팁 3: 에러 발생 시

에러가 발생한 셀부터 다시 실행하면 됩니다. 이전 셀은 이미 실행되었으므로 건너뛰어도 됩니다.

## ⚠️ 주의사항

1. **런타임 재시작 시**: 셀 1, 2는 다시 실행할 필요 없지만, 드라이브 마운트는 다시 해야 할 수 있습니다.
2. **변수 유지**: 같은 런타임 세션에서는 변수가 유지되지만, 재시작하면 초기화됩니다.
3. **셀 순서**: 반드시 순서대로 실행하세요. 순서를 바꾸면 에러가 발생할 수 있습니다.

