# Colab 런타임 재시작 가이드

## ❓ 왜 런타임 재시작 경고가 뜨나요?

**경고 메시지:**
```
WARNING: The following packages were previously imported in this runtime:
  [numpy,torch,torchgen]
You must restart the runtime in order to use newly installed versions.
```

### 원인

1. **이미 로드된 패키지**: Python이 시작될 때 `numpy`, `torch` 같은 패키지가 이미 메모리에 로드됩니다.
2. **버전 충돌**: 새로운 버전을 설치해도 메모리에 있는 이전 버전이 계속 사용됩니다.
3. **해결 필요**: 런타임을 재시작해야 새로 설치한 버전이 적용됩니다.

## ✅ 해결 방법

### 방법 1: 처음부터 순서대로 실행 (권장)

**핵심**: 패키지 설치 전에 **새로운 런타임**에서 시작하세요!

```python
# ========== [셀 1] 런타임 재시작 후 처음 실행 ==========
# ⚠️ 이 셀은 "새로운 런타임"에서 실행하세요!
# 런타임 메뉴 → "런타임 다시 시작" 클릭 후 실행

from google.colab import drive
import os
drive.mount('/content/drive')

# ... (프로젝트 다운로드 등) ...

# ========== [셀 2] 패키지 설치 ==========
# 이 셀에서 패키지를 설치합니다
!pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
!pip install "numpy>=2.0,<2.3.0"
!pip install -r requirements.txt
!pip install facenet-pytorch lpips

# ⚠️ 여기서 런타임 재시작!
print("⚠️ 런타임을 재시작하세요: 런타임 → 런타임 다시 시작")

# ========== [셀 3] 런타임 재시작 후 실행 ==========
# 위에서 재시작한 후 이 셀부터 실행
import torch
import numpy as np
print(f"PyTorch: {torch.__version__}")
print(f"NumPy: {np.__version__}")
# 이제 새 버전이 적용됩니다!
```

### 방법 2: 런타임 재시작 없이 사용 (임시 해결)

**주의**: 완벽하지 않을 수 있습니다. 가능하면 방법 1을 사용하세요.

```python
# 패키지 설치
!pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 모듈을 다시 로드 (일부만 해결됨)
import importlib
import sys

# 이미 로드된 모듈 제거
if 'torch' in sys.modules:
    del sys.modules['torch']
if 'torchvision' in sys.modules:
    del sys.modules['torchvision']
if 'numpy' in sys.modules:
    del sys.modules['numpy']

# 다시 import
import torch
import numpy as np
print(f"PyTorch: {torch.__version__}")  # 새 버전이 적용될 수도 있음
```

**문제**: 완전히 해결되지 않을 수 있습니다. 런타임 재시작이 가장 확실합니다.

## 🎯 권장 실행 순서

### 1단계: 새 런타임 시작

```
런타임 메뉴 → 런타임 다시 시작
```

### 2단계: 셀을 순서대로 실행

```python
# 셀 1: 드라이브 연결 및 프로젝트 다운로드
from google.colab import drive
drive.mount('/content/drive')
# ... (프로젝트 다운로드) ...

# 셀 2: 패키지 설치
!pip install torch==2.5.1 ...
!pip install numpy>=2.0,<2.3.0
!pip install -r requirements.txt

# ⚠️ 여기서 런타임 재시작!
print("런타임을 재시작하세요")

# 셀 3: 런타임 재시작 후 실행
import torch
import numpy as np
# 새 버전 확인
```

### 3단계: 런타임 재시작

```
런타임 메뉴 → 런타임 다시 시작
```

### 4단계: 나머지 셀 실행

재시작 후 다음 셀부터 계속 실행하세요.

## 💡 팁

### 팁 1: "런타임 다시 시작 및 모두 실행" 사용

한 번에 모든 셀을 실행하면서 재시작하려면:

```
런타임 메뉴 → 런타임 다시 시작 및 모두 실행
```

이렇게 하면 자동으로 모든 셀이 순서대로 실행됩니다.

### 팁 2: 패키지 설치를 마지막에

가능하면 패키지 설치를 모든 코드의 **마지막**에 두세요:

```python
# 1. 프로젝트 다운로드
# 2. 데이터 준비
# 3. 코드 작성
# 4. 마지막에 패키지 설치
!pip install ...
# 5. 런타임 재시작
# 6. 실행
```

### 팁 3: 설치 확인 코드 추가

```python
# 패키지 설치 후
import torch
import numpy as np

print(f"PyTorch: {torch.__version__}")
print(f"NumPy: {np.__version__}")

# 버전이 맞지 않으면 경고
if torch.__version__ != "2.5.1":
    print("⚠️ WARNING: PyTorch version mismatch! Restart runtime.")
```

## ⚠️ 주의사항

1. **런타임 재시작 시 데이터 손실**: 모든 변수와 메모리 상태가 초기화됩니다.
2. **드라이브 마운트 해제**: 재시작 후 드라이브를 다시 마운트해야 합니다.
3. **셀 실행 순서**: 재시작 후 셀을 순서대로 다시 실행해야 합니다.

## 🔄 완전한 해결책

가장 확실한 방법은 **처음부터 순서대로 실행**하는 것입니다:

1. 새 런타임 시작
2. 드라이브 연결
3. 프로젝트 다운로드
4. 패키지 설치
5. **런타임 재시작**
6. 나머지 코드 실행

이렇게 하면 경고 없이 깔끔하게 실행됩니다!

