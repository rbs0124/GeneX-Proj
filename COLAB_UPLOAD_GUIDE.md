# Colab 업로드 가이드: 어떤 파일을 압축해야 하나요?

## 📦 압축해야 할 폴더/파일

### ✅ 필수 포함 항목

```
GeneX-Proj/
├── *.py                    # 모든 Python 스크립트 (루트)
├── configs/                # 설정 파일
├── e4e/                    # e4e 모델 코드 (전체 폴더)
├── stylegan2/              # StyleGAN2 코드 (전체 폴더)
├── requirements.txt        # 패키지 의존성
├── weight_config.py        # 가중치 설정 파일
└── *.md                    # 가이드 문서 (선택사항)
```

### ❌ 제외해야 할 항목

```
GeneX-Proj/
├── __pycache__/           # Python 캐시 (자동 생성됨)
├── data/                   # 데이터셋 (별도로 올려야 함)
├── pretrained_models/      # 사전학습 모델 (별도로 올려야 함)
├── checkpoints/            # 학습된 모델 (나중에 생성됨)
├── generated_samples/      # 생성된 이미지 (나중에 생성됨)
├── logs/                   # 로그 파일 (나중에 생성됨)
├── .git/                   # Git 폴더
└── *.zip                   # 압축 파일
```

---

## 🗜️ 압축 방법

### Windows (PowerShell)

```powershell
# 프로젝트 루트에서 실행
cd D:\GeneX-Proj

# 필요한 파일만 압축
Compress-Archive -Path `
  *.py, `
  configs, `
  e4e, `
  stylegan2, `
  requirements.txt, `
  weight_config.py, `
  *.md `
  -DestinationPath GeneX-Proj_ForColab.zip `
  -Force
```

### Windows (명령 프롬프트)

```cmd
cd D:\GeneX-Proj

# 7-Zip 사용 (설치 필요)
7z a -tzip GeneX-Proj_ForColab.zip ^
  *.py ^
  configs\ ^
  e4e\ ^
  stylegan2\ ^
  requirements.txt ^
  weight_config.py ^
  *.md ^
  -xr!__pycache__ ^
  -xr!*.pyc ^
  -xr!data\ ^
  -xr!pretrained_models\ ^
  -xr!checkpoints\ ^
  -xr!generated_samples\ ^
  -xr!logs\ ^
  -xr!.git\
```

### Linux/Mac

```bash
cd /path/to/GeneX-Proj

zip -r GeneX-Proj_ForColab.zip \
  *.py \
  configs/ \
  e4e/ \
  stylegan2/ \
  requirements.txt \
  weight_config.py \
  *.md \
  -x "*/__pycache__/*" \
  -x "*.pyc" \
  -x "data/*" \
  -x "pretrained_models/*" \
  -x "checkpoints/*" \
  -x "generated_samples/*" \
  -x "logs/*" \
  -x ".git/*"
```

---

## 📋 상세 파일 목록

### 루트 디렉토리 Python 파일
```
train.py
inference.py
evaluation.py
evaluate_single.py
hyperparameter_tuning.py
my_dataloader.py
my_models.py
weight_config.py
build_map.py
logging_script.py
check_checkpoint.py
check_training_status.py
check_gpu.py
analyze_best_session.py
analyze_training_progress.py
read_evaluation_results.py
```

### 필수 폴더
```
configs/
  └── paths_config.py

e4e/
  ├── configs/
  ├── criteria/
  ├── datasets/
  ├── models/
  ├── utils/
  └── ... (전체 폴더)

stylegan2/
  ├── dnnlib/
  ├── metrics/
  ├── torch_utils/
  ├── training/
  └── ... (전체 폴더)
```

### 설정 파일
```
requirements.txt
weight_config.py
```

### 문서 (선택사항)
```
README.md
COLAB_SETUP.md
COLAB_TRAINING_GUIDE.md
INFERENCE_COLAB_GUIDE.md
```

---

## 🚫 제외할 항목 상세

### 1. 캐시 파일
- `__pycache__/` (모든 위치)
- `*.pyc`, `*.pyo`, `*.pyd`

### 2. 대용량 파일 (별도 업로드 필요)
- `data/` - 데이터셋 (수 GB)
- `pretrained_models/` - 사전학습 모델 (수 GB)
  - `e4e_ffhq_encode.pt`
  - `ffhq.pkl`
  - `model_ir_se50.pth`

### 3. 생성된 파일 (Colab에서 자동 생성)
- `checkpoints/` - 학습된 모델
- `generated_samples/` - 생성된 이미지
- `logs/` - 로그 파일

### 4. Git 관련
- `.git/` 폴더

### 5. 기타
- `*.zip` 파일
- `*.log` 파일

---

## 📊 예상 압축 크기

| 항목 | 크기 |
|------|------|
| **코드만** (압축 후) | ~5-10 MB |
| **데이터셋** | ~수 GB (별도) |
| **사전학습 모델** | ~수 GB (별도) |

---

## ✅ 최종 체크리스트

압축 전 확인:
- [ ] 모든 `.py` 파일 포함
- [ ] `configs/`, `e4e/`, `stylegan2/` 폴더 포함
- [ ] `requirements.txt`, `weight_config.py` 포함
- [ ] `__pycache__/` 제외
- [ ] `data/`, `pretrained_models/` 제외
- [ ] `checkpoints/`, `generated_samples/`, `logs/` 제외
- [ ] `.git/` 제외

---

## 🎯 빠른 압축 명령어 (Windows PowerShell)

```powershell
# 프로젝트 루트에서 실행
cd D:\GeneX-Proj

# 압축 (제외 항목 자동 제외)
Get-ChildItem -Path . -Include *.py,configs,e4e,stylegan2,requirements.txt,weight_config.py,*.md -Recurse -File | 
  Where-Object { 
    $_.FullName -notmatch '__pycache__' -and
    $_.FullName -notmatch 'data\\' -and
    $_.FullName -notmatch 'pretrained_models\\' -and
    $_.FullName -notmatch 'checkpoints\\' -and
    $_.FullName -notmatch 'generated_samples\\' -and
    $_.FullName -notmatch 'logs\\' -and
    $_.FullName -notmatch '\.git\\'
  } | 
  Compress-Archive -DestinationPath GeneX-Proj_ForColab.zip -Force
```

---

## 📝 요약

**압축해야 할 것:**
- 모든 Python 파일 (`.py`)
- `configs/`, `e4e/`, `stylegan2/` 폴더
- `requirements.txt`, `weight_config.py`
- 가이드 문서 (`.md`, 선택사항)

**제외해야 할 것:**
- `__pycache__/`, `*.pyc` (캐시)
- `data/`, `pretrained_models/` (대용량, 별도 업로드)
- `checkpoints/`, `generated_samples/`, `logs/` (생성된 파일)
- `.git/` (Git 폴더)

**예상 크기:** ~5-10 MB (코드만)

이렇게 압축하면 Colab에 빠르게 업로드할 수 있습니다! 🚀

