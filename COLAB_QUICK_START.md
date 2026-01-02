# Colab 빠른 시작 가이드

## 🚀 한 번에 실행하는 전체 스크립트

아래 코드를 Colab 노트북에 순서대로 실행하세요.

### 셀 1: 환경 설정 및 Drive 마운트

```python
# Google Drive 마운트
from google.colab import drive
drive.mount('/content/drive')

# 기존 폴더 정리
!rm -rf /content/GeneX-Proj

# 작업 디렉토리 확인
import os
print(f"현재 디렉토리: {os.getcwd()}")
```

### 셀 2: GitHub에서 코드 클론

```python
# Private 리포지토리인 경우: Personal Access Token 사용
import getpass
token = getpass.getpass('GitHub Personal Access Token: ')
!git clone -b colab https://{token}@github.com/YourUsername/GeneX-Proj.git
%cd GeneX-Proj

# Public 리포지토리인 경우:
# !git clone -b colab https://github.com/YourUsername/GeneX-Proj.git
# %cd GeneX-Proj
```

### 셀 3: 의존성 설치 (중요!)

```python
# 프로젝트 폴더로 이동 확인
%cd /content/GeneX-Proj

# 기존 PyTorch 제거 (CPU 버전이 설치되어 있을 수 있음)
!pip uninstall -y torch torchvision torchaudio

# PyTorch CUDA 버전 설치 (A100용)
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 나머지 패키지 설치
!pip install -r requirements_colab.txt

# 설치 확인
import torch
try:
    import lpips
    print(f"✅ LPIPS 설치 확인: {lpips.__version__}")
except ImportError:
    print("❌ LPIPS 설치 실패, 수동 설치 시도...")
    !pip install lpips==0.1.4

print(f"✅ PyTorch 버전: {torch.__version__}")
print(f"✅ CUDA 사용 가능: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
    print(f"✅ GPU 메모리: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"✅ CUDA 버전: {torch.version.cuda}")
else:
    print("❌ CUDA를 사용할 수 없습니다. GPU 런타임을 확인하세요.")
```

### 셀 4: 데이터셋 및 모델 준비

```python
# 데이터셋 압축 해제 (Google Drive에 업로드한 경우)
!unzip -q /content/drive/MyDrive/data_for_colab.zip -d /content/GeneX-Proj/

# 사전학습 모델 압축 해제
!unzip -q /content/drive/MyDrive/pretrained_models_for_colab.zip -d /content/GeneX-Proj/

# 확인
import os
print("데이터셋 확인:", os.path.exists('data/ff_database_map.csv'))
print("모델 확인:", os.path.exists('pretrained_models/e4e_ffhq_encode.pt'))
```

### 셀 5: 학습 시작

```python
# 학습 실행
!python train.py
```

---

## ⚠️ 문제 해결

### 문제 1: ModuleNotFoundError: No module named 'lpips'
**해결:**
```python
!pip install lpips==0.1.4
```

### 문제 2: ModuleNotFoundError: No module named 'torch'
**해결:**
```python
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 문제 3: requirements.txt가 없을 경우
**해결:**
```python
# 필수 패키지 수동 설치
!pip install lpips==0.1.4
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
!pip install tqdm pandas pillow numpy scipy matplotlib
```

---

## 📝 체크리스트

학습 시작 전 확인:
- [ ] Drive 마운트 완료
- [ ] GitHub에서 코드 클론 완료
- [ ] requirements.txt 설치 완료
- [ ] 데이터셋 압축 해제 완료
- [ ] 사전학습 모델 압축 해제 완료
- [ ] GPU 인식 확인 완료

---

이제 학습을 시작할 수 있습니다! 🚀

