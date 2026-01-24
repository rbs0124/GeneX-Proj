# Colab에서 평가 코드 사용 가이드

## 📋 개요

이 가이드는 Colab에서 `evaluate_v2.py`를 사용하여 GeneX v2.0 모델을 평가하는 방법을 설명합니다.

## 🚀 빠른 시작

### 1단계: Colab 환경 설정

기존 `COLAB_V2_SETUP.md`의 설정을 먼저 실행하세요. 그 다음 아래 평가 코드를 실행합니다.

```python
# ========== [평가 전 확인] ==========
%cd /content/GeneX-Proj

# 1. 평가에 필요한 라이브러리 설치
!pip install facenet-pytorch lpips

# 2. 설치 확인
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA 사용 가능: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# 3. 필수 파일 확인
import os
print("\n📂 필수 파일 확인:")
print(f"  - evaluate_v2.py: {os.path.exists('evaluate_v2.py')}")
print(f"  - CSV 파일: {os.path.exists('data/ff_database_map.csv')}")
print(f"  - 체크포인트 폴더: {os.path.exists('checkpoints_v2')}")

# 체크포인트 확인
if os.path.exists('checkpoints_v2'):
    checkpoints = [f for f in os.listdir('checkpoints_v2') if f.endswith('.pt')]
    print(f"  - 사용 가능한 체크포인트: {len(checkpoints)}개")
    if checkpoints:
        print(f"    예시: {checkpoints[0]}")
```

### 2단계: 평가 실행

#### 방법 1: 전체 데이터셋 평가

```python
%cd /content/GeneX-Proj

# 전체 데이터셋으로 평가 (시간이 오래 걸릴 수 있음)
!python evaluate_v2.py \
    --checkpoint ./checkpoints_v2/split_fusion_epoch_010.pt \
    --csv_path ./data/ff_database_map.csv \
    --out_dir ./output/eval_results
```

#### 방법 2: 샘플 수 제한 (빠른 테스트)

```python
%cd /content/GeneX-Proj

# 처음 100개 샘플만 평가 (테스트용)
!python evaluate_v2.py \
    --checkpoint ./checkpoints_v2/split_fusion_epoch_010.pt \
    --csv_path ./data/ff_database_map.csv \
    --out_dir ./output/eval_results \
    --limit 100
```

#### 방법 3: 특정 체크포인트 평가

```python
%cd /content/GeneX-Proj

# 여러 체크포인트를 순차적으로 평가
checkpoints = [
    'split_fusion_epoch_005.pt',
    'split_fusion_epoch_010.pt',
    'split_fusion_epoch_015.pt',
]

for ckpt in checkpoints:
    ckpt_path = f'./checkpoints_v2/{ckpt}'
    if os.path.exists(ckpt_path):
        print(f"\n{'='*60}")
        print(f"평가 중: {ckpt}")
        print(f"{'='*60}")
        !python evaluate_v2.py \
            --checkpoint {ckpt_path} \
            --csv_path ./data/ff_database_map.csv \
            --out_dir ./output/eval_results_{ckpt.replace(".pt", "")} \
            --limit 50  # 빠른 테스트
```

### 3단계: 결과 확인

```python
%cd /content/GeneX-Proj

# 결과 확인
import os
import pandas as pd

eval_dir = './output/eval_results'
if os.path.exists(eval_dir):
    # 생성된 이미지 수 확인
    images = [f for f in os.listdir(eval_dir) if f.endswith('.png')]
    print(f"생성된 이미지 수: {len(images)}")
    
    # 평가 결과 텍스트 파일 확인
    result_file = os.path.join(eval_dir, 'evaluation_results.txt')
    if os.path.exists(result_file):
        print("\n📊 평가 결과:")
        with open(result_file, 'r', encoding='utf-8') as f:
            print(f.read())
    else:
        print("⚠️ 평가 결과 파일을 찾을 수 없습니다.")
else:
    print("⚠️ 평가 결과 폴더를 찾을 수 없습니다.")
```

## 📦 완전한 Colab 노트북 예시

아래는 처음부터 끝까지 실행할 수 있는 완전한 예시입니다:

```python
# ============================================
# Colab에서 GeneX v2.0 평가 실행
# ============================================

# [1] 구글 드라이브 연결
from google.colab import drive
import os
drive.mount('/content/drive')

# [2] 프로젝트 다운로드 (기존 설정 사용)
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

# [3] 데이터셋 압축 해제
zip_path = "/content/drive/MyDrive/data.zip"
dest_path = "/content/GeneX-Proj"

if os.path.exists(zip_path):
    if not os.path.exists(dest_path):
        os.makedirs(dest_path)
    !unzip -q "{zip_path}" -d "{dest_path}"
    print("✅ 데이터셋 및 모델 배치 완료!")

# [4] 패키지 설치
%cd /content/GeneX-Proj

# PyTorch (CUDA)
!pip uninstall -y torch torchvision torchaudio
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 평가에 필요한 라이브러리
!pip install -r requirements.txt
!pip install facenet-pytorch lpips

# [5] 설치 확인
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA 사용 가능: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# [6] 평가 실행
%cd /content/GeneX-Proj

# 체크포인트 확인
checkpoints_dir = './checkpoints_v2'
if os.path.exists(checkpoints_dir):
    checkpoints = sorted([f for f in os.listdir(checkpoints_dir) if f.endswith('.pt')])
    if checkpoints:
        latest_ckpt = checkpoints[-1]
        print(f"\n📌 사용할 체크포인트: {latest_ckpt}")
        
        # 평가 실행 (100개 샘플만 테스트)
        !python evaluate_v2.py \
            --checkpoint {checkpoints_dir}/{latest_ckpt} \
            --csv_path ./data/ff_database_map.csv \
            --out_dir ./output/eval_results \
            --limit 100
        
        # 결과 확인
        print("\n" + "="*60)
        print("평가 완료! 결과 확인 중...")
        print("="*60)
        
        result_file = './output/eval_results/evaluation_results.txt'
        if os.path.exists(result_file):
            with open(result_file, 'r', encoding='utf-8') as f:
                print(f.read())
    else:
        print("⚠️ 체크포인트를 찾을 수 없습니다. 먼저 학습을 실행하세요.")
else:
    print("⚠️ checkpoints_v2 폴더를 찾을 수 없습니다.")
```

## 🔧 고급 사용법

### 결과를 드라이브에 저장

```python
# 평가 결과를 드라이브에 백업
import shutil
from datetime import datetime

eval_dir = './output/eval_results'
backup_dir = f'/content/drive/MyDrive/GeneX-Evaluation-{datetime.now().strftime("%Y%m%d_%H%M%S")}'

if os.path.exists(eval_dir):
    shutil.copytree(eval_dir, backup_dir)
    print(f"✅ 결과가 드라이브에 저장되었습니다: {backup_dir}")
```

### 여러 체크포인트 비교

```python
import pandas as pd
from IPython.display import display

# 여러 체크포인트 평가 결과 수집
results = []

checkpoints = [
    'split_fusion_epoch_005.pt',
    'split_fusion_epoch_010.pt',
    'split_fusion_epoch_015.pt',
]

for ckpt in checkpoints:
    ckpt_path = f'./checkpoints_v2/{ckpt}'
    if not os.path.exists(ckpt_path):
        continue
    
    out_dir = f'./output/eval_{ckpt.replace(".pt", "")}'
    
    # 평가 실행
    !python evaluate_v2.py \
        --checkpoint {ckpt_path} \
        --csv_path ./data/ff_database_map.csv \
        --out_dir {out_dir} \
        --limit 50
    
    # 결과 읽기
    result_file = os.path.join(out_dir, 'evaluation_results.txt')
    if os.path.exists(result_file):
        with open(result_file, 'r', encoding='utf-8') as f:
            content = f.read()
            # 결과 파싱 (간단한 예시)
            # 실제로는 정규표현식으로 파싱하거나 JSON으로 저장하는 것이 좋습니다
            results.append({
                'checkpoint': ckpt,
                'result': content
            })

# 결과 표시
for r in results:
    print(f"\n{'='*60}")
    print(f"체크포인트: {r['checkpoint']}")
    print(f"{'='*60}")
    print(r['result'])
```

## ⚠️ 주의사항

1. **메모리 사용량**: 평가는 학습보다 메모리를 적게 사용하지만, GPU 메모리가 부족하면 배치 크기를 줄이거나 샘플 수를 제한하세요.

2. **실행 시간**: 전체 데이터셋 평가는 시간이 오래 걸릴 수 있습니다. 먼저 `--limit` 옵션으로 테스트하세요.

3. **체크포인트 경로**: 체크포인트 파일이 `checkpoints_v2` 폴더에 있는지 확인하세요.

4. **CSV 파일 경로**: `data/ff_database_map.csv` 파일이 존재하는지 확인하세요.

## 🐛 문제 해결

### 문제: "facenet-pytorch" 또는 "lpips" 모듈을 찾을 수 없음

```python
!pip install facenet-pytorch lpips
```

### 문제: 체크포인트를 찾을 수 없음

```python
# 체크포인트 확인
import os
checkpoints_dir = './checkpoints_v2'
if os.path.exists(checkpoints_dir):
    checkpoints = os.listdir(checkpoints_dir)
    print(f"사용 가능한 체크포인트: {checkpoints}")
else:
    print("checkpoints_v2 폴더가 없습니다. 먼저 학습을 실행하세요.")
```

### 문제: CSV 파일을 찾을 수 없음

```python
# CSV 파일 확인
import os
csv_path = './data/ff_database_map.csv'
if os.path.exists(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path)
    print(f"CSV 파일 로드 성공: {len(df)}개 샘플")
else:
    print(f"CSV 파일을 찾을 수 없습니다: {csv_path}")
```

### 문제: CUDA out of memory

- `--limit` 옵션으로 샘플 수를 줄이세요
- Colab Pro/Pro+ 사용 고려
- 런타임 재시작 후 다시 시도

## 📊 결과 해석

평가 결과는 다음 지표를 포함합니다:

- **Kinship Similarity (Father)**: 생성된 자녀가 아버지와 얼마나 닮았는지 (0~1, 높을수록 좋음)
- **Kinship Similarity (Mother)**: 생성된 자녀가 어머니와 얼마나 닮았는지 (0~1, 높을수록 좋음)
- **LPIPS Score**: 생성된 자녀와 실제 자녀 간의 시각적 차이 (낮을수록 좋음)

자세한 내용은 `EVALUATION_GUIDE.md`를 참고하세요.

