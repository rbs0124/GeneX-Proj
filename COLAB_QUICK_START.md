# Colab 빠른 시작 가이드 (체크포인트 사용)

## 📋 개요

이미 학습된 체크포인트가 있을 때, 학습 없이 바로 평가나 추론을 실행하는 방법입니다.

## 🚀 빠른 시작 (3단계)

### 1단계: 환경 설정

```python
# ========== [1단계] 구글 드라이브 연결 ==========
from google.colab import drive
import os
drive.mount('/content/drive')

# ========== [2단계] 프로젝트 다운로드 ==========
import shutil
import getpass

os.chdir('/content')
if os.path.exists('/content/GeneX-Proj'):
    shutil.rmtree('/content/GeneX-Proj')

print("\n🔐 [보안] GitHub Personal Access Token을 입력해주세요.")
git_token = getpass.getpass('GitHub Token 입력: ')

user_name = "Youkwol"
repo_name = "GeneX-Proj"
branch_name = "sspace"
repo_url = f"https://{git_token}@github.com/{user_name}/{repo_name}.git"

print(f"\n⬇️ GitHub({branch_name} 브랜치)에서 코드를 받아옵니다...")
!git clone -b {branch_name} {repo_url}

# ========== [3단계] 데이터 및 체크포인트 다운로드 ==========
zip_path = "/content/drive/MyDrive/data.zip"
dest_path = "/content/GeneX-Proj"

if os.path.exists(zip_path):
    if not os.path.exists(dest_path):
        os.makedirs(dest_path)
    !unzip -q "{zip_path}" -d "{dest_path}"
    print("✅ 데이터셋 및 모델 배치 완료!")

# 체크포인트 다운로드
checkpoints_source = '/content/drive/MyDrive/GeneX-Checkpoints/checkpoints_v2'
checkpoints_dest = '/content/GeneX-Proj/checkpoints_v2'

if os.path.exists(checkpoints_source) and not os.path.exists(checkpoints_dest):
    import shutil
    shutil.copytree(checkpoints_source, checkpoints_dest)
    print("✅ 체크포인트 다운로드 완료!")

# ========== [4단계] 패키지 설치 ==========
%cd /content/GeneX-Proj

!pip uninstall -y torch torchvision torchaudio
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
!pip install -r requirements.txt
!pip install facenet-pytorch lpips  # 평가용

# 설치 확인
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA 사용 가능: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
```

### 2단계: 체크포인트 확인

```python
%cd /content/GeneX-Proj

import os
if os.path.exists('checkpoints_v2'):
    checkpoints = sorted([f for f in os.listdir('checkpoints_v2') if f.endswith('.pt')])
    print(f"📦 사용 가능한 체크포인트: {len(checkpoints)}개")
    for ckpt in checkpoints:
        print(f"  - {ckpt}")
    
    if checkpoints:
        latest_ckpt = checkpoints[-1]
        print(f"\n✅ 최신 체크포인트: {latest_ckpt}")
    else:
        print("⚠️ 체크포인트 파일이 없습니다.")
else:
    print("⚠️ checkpoints_v2 폴더가 없습니다.")
```

### 3단계: 평가 또는 추론 실행

#### 옵션 A: 평가 실행

```python
%cd /content/GeneX-Proj

# 체크포인트 확인
checkpoints = sorted([f for f in os.listdir('checkpoints_v2') if f.endswith('.pt')])
if checkpoints:
    latest_ckpt = checkpoints[-1]
    ckpt_path = f'./checkpoints_v2/{latest_ckpt}'
    
    print(f"\n📊 평가 시작: {latest_ckpt}")
    !python evaluate_v2.py \
        --checkpoint {ckpt_path} \
        --csv_path ./data/ff_database_map.csv \
        --out_dir ./output/eval_results \
        --limit 100  # 빠른 테스트 (전체 평가는 --limit 제거)
    
    # 결과 확인
    result_file = './output/eval_results/evaluation_results.txt'
    if os.path.exists(result_file):
        print("\n" + "="*60)
        print("평가 결과:")
        print("="*60)
        with open(result_file, 'r', encoding='utf-8') as f:
            print(f.read())
else:
    print("⚠️ 체크포인트를 찾을 수 없습니다.")
```

#### 옵션 B: 추론 실행 (단일 이미지)

```python
%cd /content/GeneX-Proj

# 체크포인트 확인
checkpoints = sorted([f for f in os.listdir('checkpoints_v2') if f.endswith('.pt')])
if checkpoints:
    latest_ckpt = checkpoints[-1]
    ckpt_path = f'./checkpoints_v2/{latest_ckpt}'
    
    # 추론 실행 (예시)
    !python inference_v2.py \
        --father_path ./data/test/father.jpg \
        --mother_path ./data/test/mother.jpg \
        --checkpoint {ckpt_path} \
        --out_image ./output/child.png
else:
    print("⚠️ 체크포인트를 찾을 수 없습니다.")
```

## 📝 요약

1. **학습 불필요**: 이미 체크포인트가 있으면 학습 단계를 건너뛸 수 있습니다
2. **평가/추론만 실행**: 체크포인트를 로드하고 바로 평가나 추론을 실행합니다
3. **시간 절약**: 학습에 수 시간이 걸리지만, 평가/추론은 몇 분 안에 완료됩니다

## 🔄 학습이 필요한 경우

다음 경우에만 학습을 실행하세요:

1. **새로운 데이터셋으로 학습**: 다른 데이터로 모델을 학습하고 싶을 때
2. **하이퍼파라미터 조정**: 학습률, 배치 크기 등을 변경하고 싶을 때
3. **더 많은 에포크**: 더 오래 학습하여 성능을 향상시키고 싶을 때

## 📚 관련 문서

- **`COLAB_V2_SETUP.md`**: 전체 설정 가이드 (학습 포함)
- **`COLAB_EVALUATION_GUIDE.md`**: 평가 코드 사용 가이드
- **`COLAB_CHECKPOINT_GUIDE.md`**: 체크포인트 관리 가이드

