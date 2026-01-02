# Colab 데이터 업로드 가이드

GitHub에는 코드만 있고, 데이터셋과 사전학습 모델은 별도로 올려야 합니다.

## 📦 압축해야 할 폴더

### 1️⃣ 데이터셋 폴더: `data/`

```
data/
├── ff_database_map.csv          # 필수: 데이터셋 맵 파일
└── FF-Database/                 # 필수: 이미지 데이터셋
    ├── train/
    │   └── train/
    │       └── ... (이미지 파일들)
    └── validation/
        └── validation/
            └── ... (이미지 파일들)
```

**압축 명령어:**
```powershell
# Windows PowerShell
cd D:\GeneX-Proj
Compress-Archive -Path data\ff_database_map.csv,data\FF-Database -DestinationPath data_for_colab.zip -Force
```

```bash
# Linux/Mac
cd /path/to/GeneX-Proj
zip -r data_for_colab.zip data/ff_database_map.csv data/FF-Database
```

---

### 2️⃣ 사전학습 모델 폴더: `pretrained_models/`

```
pretrained_models/
├── e4e_ffhq_encode.pt      # e4e 인코더 모델 (~250 MB)
├── ffhq.pkl                # StyleGAN2 모델 (~500 MB)
└── model_ir_se50.pth       # ArcFace 모델 (~150 MB)
```

**압축 명령어:**
```powershell
# Windows PowerShell
cd D:\GeneX-Proj
Compress-Archive -Path pretrained_models -DestinationPath pretrained_models_for_colab.zip -Force
```

```bash
# Linux/Mac
cd /path/to/GeneX-Proj
zip -r pretrained_models_for_colab.zip pretrained_models/
```

---

## 📊 예상 크기

| 폴더 | 압축 전 | 압축 후 (예상) |
|------|---------|----------------|
| `data/` | ~수 GB | ~수 GB (이미지라 압축률 낮음) |
| `pretrained_models/` | ~900 MB | ~800 MB |

---

## 🚀 Colab에서 업로드 방법

### 방법 1: Google Drive에 업로드 후 마운트 (권장)

**Step 1: 로컬에서 압축**
```powershell
# 데이터셋 압축
Compress-Archive -Path data\ff_database_map.csv,data\FF-Database -DestinationPath data_for_colab.zip

# 사전학습 모델 압축
Compress-Archive -Path pretrained_models -DestinationPath pretrained_models_for_colab.zip
```

**Step 2: Google Drive에 업로드**
- `data_for_colab.zip` → Drive에 업로드
- `pretrained_models_for_colab.zip` → Drive에 업로드

**Step 3: Colab에서 압축 해제**
```python
from google.colab import drive
drive.mount('/content/drive')

# 데이터셋 압축 해제
!unzip -q /content/drive/MyDrive/data_for_colab.zip -d /content/GeneX-Proj/
# 또는
!unzip -q /content/drive/MyDrive/data_for_colab.zip -d /content/

# 사전학습 모델 압축 해제
!unzip -q /content/drive/MyDrive/pretrained_models_for_colab.zip -d /content/GeneX-Proj/
# 또는
!unzip -q /content/drive/MyDrive/pretrained_models_for_colab.zip -d /content/
```

---

### 방법 2: Colab에 직접 업로드 (작은 파일만)

**사전학습 모델만 직접 업로드 (데이터셋은 Drive 사용 권장)**

```python
from google.colab import files

# 파일 업로드 (브라우저에서 선택)
uploaded = files.upload()

# 압축 해제
!unzip -q pretrained_models_for_colab.zip -d /content/GeneX-Proj/
```

---

## 📋 최종 체크리스트

### 데이터셋 (`data/`)
- [ ] `ff_database_map.csv` 포함
- [ ] `FF-Database/` 폴더 전체 포함
- [ ] 압축 파일 생성: `data_for_colab.zip`
- [ ] Google Drive에 업로드

### 사전학습 모델 (`pretrained_models/`)
- [ ] `e4e_ffhq_encode.pt` 포함
- [ ] `ffhq.pkl` 포함
- [ ] `model_ir_se50.pth` 포함
- [ ] 압축 파일 생성: `pretrained_models_for_colab.zip`
- [ ] Google Drive에 업로드

---

## 🎯 빠른 업로드 스크립트 (Colab)

```python
# Colab 노트북 첫 셀들

# 1. Drive 마운트
from google.colab import drive
drive.mount('/content/drive')

# 2. 프로젝트 클론 (GitHub에서)
!git clone https://github.com/YourUsername/GeneX-Proj.git
%cd GeneX-Proj

# 3. 데이터셋 압축 해제
!unzip -q /content/drive/MyDrive/data_for_colab.zip -d /content/GeneX-Proj/

# 4. 사전학습 모델 압축 해제
!unzip -q /content/drive/MyDrive/pretrained_models_for_colab.zip -d /content/GeneX-Proj/

# 5. 확인
import os
print("데이터셋 확인:", os.path.exists('data/ff_database_map.csv'))
print("모델 확인:", os.path.exists('pretrained_models/e4e_ffhq_encode.pt'))
```

---

## ⚠️ 주의사항

1. **데이터셋 크기**: 수 GB이므로 Google Drive 사용 권장
2. **압축 시간**: 데이터셋 압축은 시간이 오래 걸릴 수 있음
3. **경로 확인**: 압축 해제 후 경로가 올바른지 확인
   - `data/ff_database_map.csv` 존재 확인
   - `pretrained_models/e4e_ffhq_encode.pt` 존재 확인

---

## 📝 요약

**압축할 폴더:**
1. `data/` → `data_for_colab.zip` (데이터셋 + 맵 파일)
2. `pretrained_models/` → `pretrained_models_for_colab.zip` (3개 모델 파일)

**업로드 방법:**
- Google Drive에 업로드 후 Colab에서 마운트 (권장)
- 또는 Colab에 직접 업로드 (작은 파일만)

이렇게 하면 GitHub 코드와 함께 Colab에서 사용할 수 있습니다! 🚀

