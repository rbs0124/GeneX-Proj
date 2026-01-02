# 코랩 환경 설정 가이드

이 가이드는 로컬 환경(Windows, RTX 3070)에서 작성된 코드를 Google Colab (A100 GPU)에서 실행하기 위한 설정 방법입니다.

## 1. 코랩 노트북 초기 설정

### 1.1 Google Drive 마운트 (선택사항)
데이터셋과 모델을 Drive에 저장한 경우:

```python
from google.colab import drive
drive.mount('/content/drive')
```

### 1.2 저장소 클론 또는 파일 업로드
```python
# 방법 1: GitHub에서 클론
!git clone https://github.com/YourUsername/GeneX-Proj.git
%cd GeneX-Proj

# 방법 2: Google Drive에서 복사
# !cp -r /content/drive/MyDrive/GeneX-Proj /content/
# %cd /content/GeneX-Proj
```

### 1.3 의존성 설치
```python
!pip install lpips
!pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
!pip install tqdm pandas pillow
```

## 2. colab_config.py 설정

`colab_config.py` 파일을 열어서 경로를 코랩 환경에 맞게 수정:

```python
# 예시 1: 코랩 파일 시스템 사용
BASE_PATH = '/content'

# 예시 2: Google Drive 사용
BASE_PATH = '/content/drive/MyDrive'

# 그 다음 모든 경로가 자동으로 설정됨
DATASET_MAP_PATH = f'{BASE_PATH}/GeneX-Proj/data/ff_database_map.csv'
# ...
```

## 3. 데이터셋 준비

### 3.1 CSV 파일 경로 수정
`ff_database_map.csv` 파일 내의 경로를 Linux 형식으로 변경:

**변경 전 (Windows):**
```
./data/FF-Database\train\train\Asia\...
```

**변경 후 (Linux/코랩):**
```
./data/FF-Database/train/train/Asia/...
```

또는 Python 스크립트로 일괄 변경:
```python
import pandas as pd

df = pd.read_csv('data/ff_database_map.csv')
df['father_path'] = df['father_path'].str.replace('\\', '/')
df['mother_path'] = df['mother_path'].str.replace('\\', '/')
df['child_path'] = df['child_path'].str.replace('\\', '/')
df.to_csv('data/ff_database_map.csv', index=False)
```

## 4. 사전 학습 모델 준비

사전 학습 모델을 코랩에 업로드:

```python
# Google Drive에 업로드한 경우
!cp /content/drive/MyDrive/pretrained_models/* /content/GeneX-Proj/pretrained_models/

# 또는 직접 다운로드
# !mkdir -p pretrained_models
# !wget [모델 URL] -O pretrained_models/e4e_ffhq_encode.pt
```

## 5. 학습 실행

```python
# 학습 시작
!python train.py
```

## 6. 주요 차이점

### 로컬 vs 코랩

| 항목 | 로컬 (Windows) | 코랩 (Linux) |
|------|---------------|--------------|
| GPU | RTX 3070 (8GB) | A100 (40GB) |
| 배치 크기 | 4 | 16~32 |
| num_workers | 2 | 8~16 |
| 경로 구분자 | `\` | `/` |
| GPU 아키텍처 | 8.6 | 자동 감지 |

## 7. 문제 해결

### 7.1 경로 오류
- 모든 경로가 `/`로 구분되어 있는지 확인
- `colab_config.py`의 `BASE_PATH`가 올바른지 확인

### 7.2 GPU 메모리 오류
- `BATCH_SIZE`를 줄이기 (16 → 8 → 4)
- `NUM_WORKERS`를 줄이기 (8 → 4 → 2)

### 7.3 모델 로드 오류
- 사전 학습 모델 경로 확인
- 파일이 실제로 존재하는지 확인

### 7.4 데이터셋 로드 오류
- CSV 파일 내 경로가 Linux 형식인지 확인
- 이미지 파일이 실제로 존재하는지 확인

## 8. 체크포인트 저장

코랩 세션은 종료되면 파일이 삭제되므로, 주기적으로 Google Drive에 백업:

```python
# 학습 중간에 백업
!cp -r checkpoints /content/drive/MyDrive/GeneX-Proj/backup/
```

또는 `colab_config.py`에서 출력 경로를 Drive로 설정:
```python
OUTPUT_DIR = f'{DRIVE_MOUNT_PATH}/GeneX-Proj/checkpoints'
```

## 9. 빠른 시작 스크립트

코랩 노트북 첫 셀에 다음을 추가:

```python
# 환경 설정
import os
import sys

# Drive 마운트
from google.colab import drive
drive.mount('/content/drive')

# 저장소 클론
!git clone https://github.com/YourUsername/GeneX-Proj.git
%cd GeneX-Proj

# 의존성 설치
!pip install lpips torch torchvision tqdm pandas pillow

# colab_config.py 수정 (필요시)
# BASE_PATH = '/content/drive/MyDrive'  # 또는 '/content'

print("설정 완료!")
```

이제 `!python train.py`로 학습을 시작할 수 있습니다.

