# Colab에서 체크포인트(가중치) 사용 가이드

## 📋 개요

학습된 모델 가중치(체크포인트)를 Colab에서 사용하는 방법을 설명합니다.

## 🚀 방법 1: 구글 드라이브에 직접 업로드 (권장)

### 1단계: 로컬에서 체크포인트 준비

학습이 완료되면 `checkpoints_v2` 폴더에 체크포인트 파일이 생성됩니다:

```
checkpoints_v2/
├── split_fusion_epoch_001.pt
├── split_fusion_epoch_002.pt
├── ...
└── split_fusion_epoch_010.pt
```

### 2단계: 구글 드라이브에 업로드

**옵션 A: 웹 브라우저로 업로드**
1. [Google Drive](https://drive.google.com) 접속
2. `MyDrive` 폴더에 `GeneX-Checkpoints` 폴더 생성
3. `checkpoints_v2` 폴더 전체를 드래그 앤 드롭으로 업로드

**옵션 B: zip 파일로 압축 후 업로드**
```bash
# 로컬에서 실행
cd D:\GeneX-Proj
zip -r checkpoints_v2.zip checkpoints_v2/
```
그 다음 `checkpoints_v2.zip` 파일을 드라이브에 업로드

### 3단계: Colab에서 체크포인트 다운로드

```python
# ========== [체크포인트 다운로드] ==========
from google.colab import drive
import os
import shutil

# 드라이브 연결
drive.mount('/content/drive')

# 체크포인트 경로 설정
checkpoints_source = '/content/drive/MyDrive/GeneX-Checkpoints/checkpoints_v2'
checkpoints_dest = '/content/GeneX-Proj/checkpoints_v2'

# 프로젝트 폴더로 복사
if os.path.exists(checkpoints_source):
    if os.path.exists(checkpoints_dest):
        shutil.rmtree(checkpoints_dest)
    shutil.copytree(checkpoints_source, checkpoints_dest)
    print("✅ 체크포인트 다운로드 완료!")
    
    # 체크포인트 확인
    checkpoints = [f for f in os.listdir(checkpoints_dest) if f.endswith('.pt')]
    print(f"📦 사용 가능한 체크포인트: {len(checkpoints)}개")
    for ckpt in sorted(checkpoints):
        print(f"  - {ckpt}")
else:
    print("⚠️ 체크포인트를 찾을 수 없습니다. 드라이브 경로를 확인하세요.")
```

## 🚀 방법 2: data.zip에 포함시키기

기존 `data.zip` 파일에 체크포인트를 포함시킬 수도 있습니다.

### 1단계: data.zip 구조 수정

```
data.zip
├── data/
│   └── ff_database_map.csv
├── pretrained_models/
│   ├── e4e_ffhq_encode.pt
│   └── ffhq.pkl
└── checkpoints_v2/          # ⬅️ 추가
    ├── split_fusion_epoch_001.pt
    ├── split_fusion_epoch_002.pt
    └── ...
```

### 2단계: Colab에서 자동으로 압축 해제

기존 `COLAB_V2_SETUP.md`의 압축 해제 코드가 자동으로 체크포인트도 함께 풀어줍니다:

```python
# 기존 코드 (수정 불필요)
zip_path = "/content/drive/MyDrive/data.zip"
dest_path = "/content/GeneX-Proj"

if os.path.exists(zip_path):
    !unzip -q "{zip_path}" -d "{dest_path}"
    print("✅ 데이터셋, 모델, 체크포인트 배치 완료!")
```

## 📝 완전한 예시: 체크포인트 포함 평가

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

# 체크포인트 별도 다운로드 (data.zip에 없을 경우)
checkpoints_source = '/content/drive/MyDrive/GeneX-Checkpoints/checkpoints_v2'
checkpoints_dest = '/content/GeneX-Proj/checkpoints_v2'

if os.path.exists(checkpoints_source) and not os.path.exists(checkpoints_dest):
    shutil.copytree(checkpoints_source, checkpoints_dest)
    print("✅ 체크포인트 다운로드 완료!")

# ========== [4단계] 패키지 설치 ==========
%cd /content/GeneX-Proj

!pip uninstall -y torch torchvision torchaudio
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
!pip install -r requirements.txt
!pip install facenet-pytorch lpips

# ========== [5단계] 체크포인트 확인 ==========
%cd /content/GeneX-Proj

if os.path.exists('checkpoints_v2'):
    checkpoints = sorted([f for f in os.listdir('checkpoints_v2') if f.endswith('.pt')])
    print(f"\n📦 사용 가능한 체크포인트: {len(checkpoints)}개")
    for ckpt in checkpoints:
        print(f"  - {ckpt}")
    
    if checkpoints:
        latest_ckpt = checkpoints[-1]
        print(f"\n✅ 최신 체크포인트: {latest_ckpt}")
    else:
        print("⚠️ 체크포인트가 없습니다.")
else:
    print("⚠️ checkpoints_v2 폴더가 없습니다.")

# ========== [6단계] 평가 실행 ==========
%cd /content/GeneX-Proj

# 체크포인트가 있으면 평가 실행
if os.path.exists('checkpoints_v2'):
    checkpoints = sorted([f for f in os.listdir('checkpoints_v2') if f.endswith('.pt')])
    if checkpoints:
        latest_ckpt = checkpoints[-1]
        ckpt_path = f'./checkpoints_v2/{latest_ckpt}'
        
        print(f"\n📊 평가 시작: {latest_ckpt}")
        !python evaluate_v2.py \
            --checkpoint {ckpt_path} \
            --csv_path ./data/ff_database_map.csv \
            --out_dir ./output/eval_results \
            --limit 100
        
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
else:
    print("⚠️ checkpoints_v2 폴더를 찾을 수 없습니다.")
```

## 💾 체크포인트 백업 (Colab → 드라이브)

Colab에서 학습한 체크포인트를 드라이브에 백업하는 방법:

```python
# 학습 완료 후 체크포인트 백업
from google.colab import drive
import shutil
from datetime import datetime

drive.mount('/content/drive')

# 백업 폴더 생성
backup_dir = '/content/drive/MyDrive/GeneX-Checkpoints'
os.makedirs(backup_dir, exist_ok=True)

# 체크포인트 복사
checkpoints_source = '/content/GeneX-Proj/checkpoints_v2'
checkpoints_backup = f'{backup_dir}/checkpoints_v2_{datetime.now().strftime("%Y%m%d_%H%M%S")}'

if os.path.exists(checkpoints_source):
    shutil.copytree(checkpoints_source, checkpoints_backup)
    print(f"✅ 체크포인트가 백업되었습니다: {checkpoints_backup}")
    
    # 또는 최신 체크포인트만 백업
    latest_ckpt = sorted([f for f in os.listdir(checkpoints_source) if f.endswith('.pt')])[-1]
    shutil.copy(
        f'{checkpoints_source}/{latest_ckpt}',
        f'{backup_dir}/{latest_ckpt}'
    )
    print(f"✅ 최신 체크포인트 백업: {latest_ckpt}")
```

## 📊 체크포인트 파일 크기

체크포인트 파일은 보통 **50MB ~ 200MB** 정도입니다:
- `split_fusion_epoch_010.pt`: 약 50-100MB (모델 가중치만)
- 여러 체크포인트를 함께 올리면 용량이 커질 수 있습니다

## ⚠️ 주의사항

1. **드라이브 용량**: 체크포인트 파일이 크므로 드라이브 용량을 확인하세요
2. **파일명**: 체크포인트 파일명이 정확한지 확인하세요
3. **경로**: Colab에서 체크포인트 경로가 올바른지 확인하세요

## 🔍 문제 해결

### 문제: 체크포인트를 찾을 수 없음

```python
# 경로 확인
import os
print("현재 디렉토리:", os.getcwd())
print("checkpoints_v2 존재:", os.path.exists('checkpoints_v2'))

if os.path.exists('checkpoints_v2'):
    checkpoints = os.listdir('checkpoints_v2')
    print(f"체크포인트 파일: {checkpoints}")
```

### 문제: 드라이브에서 체크포인트를 찾을 수 없음

```python
# 드라이브 경로 확인
from google.colab import drive
drive.mount('/content/drive')

checkpoints_path = '/content/drive/MyDrive/GeneX-Checkpoints/checkpoints_v2'
print(f"체크포인트 경로 존재: {os.path.exists(checkpoints_path)}")

if os.path.exists(checkpoints_path):
    checkpoints = os.listdir(checkpoints_path)
    print(f"드라이브의 체크포인트: {checkpoints}")
```

## 📝 요약

1. **로컬 → 드라이브**: 체크포인트 폴더를 드라이브에 업로드
2. **드라이브 → Colab**: Colab에서 드라이브를 마운트하고 체크포인트 복사
3. **평가 실행**: `evaluate_v2.py`로 평가 실행

가장 간단한 방법은 **방법 1**을 사용하는 것입니다!

