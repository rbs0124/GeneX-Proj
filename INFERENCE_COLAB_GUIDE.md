# inference.py - Google Colab A100 GPU 사용 가이드

## 변경 사항 요약

`inference.py`가 자동으로 Colab 환경을 감지하고 `colab_config.py`의 경로를 사용하도록 수정되었습니다.

## 필요한 설정

### 1. colab_config.py 확인

`colab_config.py` 파일에서 다음 경로가 올바르게 설정되어 있는지 확인:

```python
# colab_config.py
BASE_PATH = '/content'  # 또는 '/content/drive/MyDrive' (Google Drive 사용 시)

E4E_CHECKPOINT_PATH = f'{BASE_PATH}/GeneX-Proj/pretrained_models/e4e_ffhq_encode.pt'
STYLEGAN2_CHECKPOINT_PATH = f'{BASE_PATH}/GeneX-Proj/pretrained_models/ffhq.pkl'
OUTPUT_DIR = f'{BASE_PATH}/GeneX-Proj/checkpoints'
```

### 2. 파일 구조 확인

Colab에서 다음 구조로 파일이 있어야 합니다:

```
/content/GeneX-Proj/  (또는 /content/drive/MyDrive/GeneX-Proj/)
├── inference.py
├── colab_config.py
├── my_models.py
├── pretrained_models/
│   ├── e4e_ffhq_encode.pt
│   └── ffhq.pkl
├── checkpoints/
│   └── best_mlp_phase1.pt
└── e4e/
└── stylegan2/
```

## 사용 방법

### 기본 사용 (Colab)

```python
!python inference.py \
  --father_path /content/father.jpg \
  --mother_path /content/mother.jpg \
  --output_path /content/generated_child.png
```

### 특정 체크포인트 사용

```python
!python inference.py \
  --father_path /content/father.jpg \
  --mother_path /content/mother.jpg \
  --output_path /content/generated_child.png \
  --checkpoint /content/GeneX-Proj/checkpoints/mlp_phase1_epoch_10.pt
```

### 여러 샘플 생성

```python
!python inference.py \
  --father_path /content/father.jpg \
  --mother_path /content/mother.jpg \
  --output_path /content/generated_child.png \
  --num_samples 5 \
  --diversity 0.3
```

## 자동 감지 기능

`inference.py`는 다음을 자동으로 감지합니다:

1. **Colab 환경 감지**: `COLAB_GPU` 환경변수 또는 `google.colab` 모듈 확인
2. **경로 자동 설정**: `colab_config.py`가 있으면 자동으로 Colab 경로 사용
3. **로컬 환경 폴백**: `colab_config.py`가 없으면 로컬 경로 사용

## 주요 변경 사항

### 변경 전 (하드코딩된 경로)
```python
E4E_CHECKPOINT_PATH = './pretrained_models/e4e_ffhq_encode.pt'
STYLEGAN2_CHECKPOINT_PATH = './pretrained_models/ffhq.pkl'
MLP_CHECKPOINT_PATH = './checkpoints/best_mlp_phase1.pt'
```

### 변경 후 (자동 감지)
```python
# Colab 환경이면 colab_config.py의 경로 사용
# 로컬 환경이면 기본 경로 사용
if COLAB_CONFIG and IS_COLAB:
    E4E_CHECKPOINT_PATH = COLAB_CONFIG['E4E_CHECKPOINT_PATH']
    STYLEGAN2_CHECKPOINT_PATH = COLAB_CONFIG['STYLEGAN2_CHECKPOINT_PATH']
    MLP_CHECKPOINT_PATH = os.path.join(COLAB_CONFIG['OUTPUT_DIR'], 'best_mlp_phase1.pt')
else:
    # 로컬 기본 경로
    ...
```

## 문제 해결

### 1. 경로 오류

**오류**: `FileNotFoundError: 이미지를 찾을 수 없습니다`

**해결**:
- `colab_config.py`의 `BASE_PATH`가 올바른지 확인
- 파일이 실제로 존재하는지 확인
- 절대 경로 사용 권장

### 2. 모델 로드 오류

**오류**: `FileNotFoundError: [Errno 2] No such file or directory`

**해결**:
- 사전 학습 모델이 올바른 경로에 있는지 확인
- `colab_config.py`의 경로가 실제 파일 위치와 일치하는지 확인

### 3. 체크포인트 오류

**오류**: `KeyError: 'model_state_dict'`

**해결**:
- 체크포인트 파일이 올바른 형식인지 확인
- `--checkpoint` 인자로 다른 체크포인트 시도

## Colab 노트북 예시

```python
# 셀 1: 환경 설정
from google.colab import drive
drive.mount('/content/drive')

# 셀 2: 저장소 클론 또는 파일 업로드
!git clone https://github.com/YourUsername/GeneX-Proj.git
%cd GeneX-Proj

# 셀 3: 의존성 설치
!pip install lpips torch torchvision tqdm pandas pillow

# 셀 4: colab_config.py 수정 (필요시)
# BASE_PATH = '/content/drive/MyDrive'  # Google Drive 사용 시

# 셀 5: 추론 실행
!python inference.py \
  --father_path /content/drive/MyDrive/father.jpg \
  --mother_path /content/drive/MyDrive/mother.jpg \
  --output_path /content/drive/MyDrive/generated_child.png
```

## 참고사항

- A100 GPU는 메모리가 충분하므로 `--num_samples`를 크게 설정해도 됩니다
- Google Drive에 결과를 저장하려면 `--output_path`를 Drive 경로로 설정하세요
- Colab 세션은 종료되면 파일이 삭제되므로, 중요한 결과는 Drive에 저장하세요

