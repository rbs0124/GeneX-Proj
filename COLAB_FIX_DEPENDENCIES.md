# Colab 의존성 문제 해결 가이드

## 🔧 문제 해결 방법

### 문제 1: PyTorch 버전 불일치

**에러 메시지:**
```
torchaudio 2.5.1+cu121 requires torch==2.5.1, but you have torch 2.2.2
```

**해결 방법:**

```python
# 1. 기존 PyTorch 제거
!pip uninstall -y torch torchvision torchaudio

# 2. 일관된 버전으로 재설치
!pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 3. 런타임 재시작 필수!
# 런타임 메뉴 → 런타임 다시 시작
```

### 문제 2: NumPy 버전 충돌

**에러 메시지:**
```
opencv-python requires numpy<2.3.0,>=2, but you have numpy 1.26.4
```

**해결 방법:**

```python
# NumPy 2.0 이상으로 업그레이드
!pip install "numpy>=2.0,<2.3.0"

# 또는 특정 버전 설치
!pip install numpy==2.0.0

# 런타임 재시작
```

### 문제 3: 런타임 재시작 필요

**에러 메시지:**
```
WARNING: The following packages were previously imported in this runtime:
  [numpy,torch,torchgen]
You must restart the runtime in order to use newly installed versions.
```

**해결 방법:**

1. **런타임 메뉴에서 재시작:**
   - `런타임` → `런타임 다시 시작` 클릭

2. **또는 코드로 재시작:**
```python
import os
os.kill(os.getpid(), 9)  # 현재 런타임 종료 (수동 재시작 필요)
```

### 문제 4: KeyboardInterrupt (패키지 로딩 중단)

**원인:** 패키지 설치 중 중단되거나 런타임이 불안정한 상태

**해결 방법:**

1. **런타임 완전 재시작:**
   - `런타임` → `런타임 다시 시작 및 모두 실행` 클릭

2. **단계별 설치:**
```python
# 한 번에 하나씩 설치
!pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
!pip install torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
!pip install torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 런타임 재시작 후
!pip install "numpy>=2.0,<2.3.0"
!pip install facenet-pytorch lpips
```

## 📋 완전한 재설치 스크립트

```python
# ========== [의존성 문제 완전 해결] ==========
import os
import sys

# 1. 기존 패키지 제거 (선택사항, 주의: 다른 패키지도 제거될 수 있음)
# !pip uninstall -y torch torchvision torchaudio numpy

# 2. PyTorch 일관된 버전 설치
print("Installing PyTorch 2.5.1...")
!pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 3. NumPy 업그레이드
print("Upgrading NumPy...")
!pip install "numpy>=2.0,<2.3.0" --upgrade

# 4. 프로젝트 패키지 설치
%cd /content/GeneX-Proj
print("Installing project dependencies...")
!pip install -r requirements.txt

# 5. 평가용 라이브러리
print("Installing evaluation libraries...")
!pip install facenet-pytorch lpips

# 6. 설치 확인
print("\n" + "="*60)
print("Installation Summary:")
print("="*60)
import torch
import numpy as np
print(f"PyTorch: {torch.__version__}")
print(f"NumPy: {np.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

print("\n⚠️ IMPORTANT: Restart runtime after installation!")
print("Runtime → Restart runtime")
print("="*60)
```

## 🚀 권장 설치 순서

### 1단계: 런타임 재시작 (깨끗한 상태)

```
런타임 → 런타임 다시 시작
```

### 2단계: PyTorch 설치

```python
!pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

### 3단계: 런타임 재시작

```
런타임 → 런타임 다시 시작
```

### 4단계: 나머지 패키지 설치

```python
!pip install "numpy>=2.0,<2.3.0"
%cd /content/GeneX-Proj
!pip install -r requirements.txt
!pip install facenet-pytorch lpips
```

### 5단계: 설치 확인

```python
import torch
import numpy as np
print(f"PyTorch: {torch.__version__}")
print(f"NumPy: {np.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
```

## ⚠️ 주의사항

1. **런타임 재시작 필수**: PyTorch나 NumPy 같은 핵심 패키지를 설치한 후에는 반드시 런타임을 재시작해야 합니다.

2. **버전 일관성**: PyTorch, torchvision, torchaudio는 같은 버전으로 설치하는 것이 좋습니다.

3. **NumPy 2.0**: 일부 패키지가 NumPy 2.0을 요구하지만, 호환성 문제가 있을 수 있습니다. 문제가 있으면 `numpy==1.26.4`로 다운그레이드하세요.

4. **단계별 설치**: 한 번에 모든 패키지를 설치하지 말고, 단계별로 설치하고 확인하세요.

## 🔍 문제가 계속되면

1. **새 런타임 시작**: `런타임` → `런타임 다시 시작 및 모두 실행`
2. **환경 초기화**: 모든 셀을 처음부터 다시 실행
3. **Colab Pro+ 사용**: 더 안정적인 환경 제공

