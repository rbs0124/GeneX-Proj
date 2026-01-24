# GeneX v2.0 평가 가이드

## 개요

`evaluate_v2.py`는 KinStyle 논문 기준으로 GeneX v2.0 모델의 성능을 평가하는 스크립트입니다.

**측정 지표:**
- **Kinship Similarity**: 생성된 자녀가 부모와 얼마나 닮았는지 (FaceNet 기반 Cosine Similarity)
- **LPIPS**: 생성된 자녀와 실제 자녀(Ground Truth) 간의 시각적 유사도
- **FID**: 생성된 이미지의 품질/다양성 (별도 계산 필요)

## 사전 준비

### 1. 필수 라이브러리 설치

```bash
pip install facenet-pytorch lpips
```

### 2. 테스트 데이터 준비

평가를 위해 두 가지 방법 중 하나를 선택할 수 있습니다:

#### 방법 1: CSV 파일 사용 (권장)

학습 데이터와 동일한 형식의 CSV 파일을 준비합니다:

```csv
family_id,father_path,mother_path,child_path
0,./data/test/father/001.png,./data/test/mother/001.png,./data/test/child/001.png
1,./data/test/father/002.png,./data/test/mother/002.png,./data/test/child/002.png
```

**주의:** `child_path`는 LPIPS 측정용이며, 없어도 Kinship Similarity는 측정 가능합니다.

#### 방법 2: 폴더 구조 사용

다음과 같은 폴더 구조를 준비합니다:

```
data/test/
├── father/
│   ├── 001.jpg
│   ├── 002.jpg
│   └── ...
├── mother/
│   ├── 001.jpg
│   ├── 002.jpg
│   └── ...
└── child/  (선택사항, LPIPS 측정용)
    ├── 001.jpg
    ├── 002.jpg
    └── ...
```

**주의:** `father/`와 `mother/` 폴더의 파일명이 동일해야 합니다.

## 사용 방법

### 기본 사용법 (CSV 파일)

```bash
python evaluate_v2.py \
    --checkpoint ./checkpoints_v2/split_fusion_epoch_010.pt \
    --test_csv ./data/test_map.csv \
    --out_dir ./output/eval_results
```

### 폴더 구조 사용

```bash
python evaluate_v2.py \
    --checkpoint ./checkpoints_v2/split_fusion_epoch_010.pt \
    --test_dir ./data/test \
    --out_dir ./output/eval_results
```

### 인자 설명

- `--checkpoint`: 학습된 SplitFusion 체크포인트 경로 (필수)
- `--test_csv`: 테스트 데이터 CSV 파일 경로 (선택, `--test_dir`와 둘 중 하나 필수)
- `--test_dir`: 테스트 데이터 폴더 경로 (선택, `--test_csv`와 둘 중 하나 필수)
- `--out_dir`: 생성된 자녀 이미지 저장 폴더 (기본값: `./output/evaluation_results`)

## 결과 해석

### 출력 예시

```
============================================================
  Evaluation Results (GeneX v2.0)
============================================================
Number of samples: 100

[Kinship Similarity]
  Father: 0.6234 ± 0.0456
  Mother: 0.6156 ± 0.0432
  Average: 0.6195

[LPIPS Score] (Lower is better)
  Average: 0.2845 ± 0.0234
  (측정 샘플 수: 100/100)

[Generated Images]
  저장 위치: ./output/eval_results
  총 100개 이미지 생성됨

[FID 계산 방법]
  실제 자녀 이미지 폴더와 생성된 이미지 폴더의 FID를 계산하려면:
  pip install pytorch-fid
  python -m pytorch_fid <실제_자녀_폴더> ./output/eval_results
============================================================
```

### 지표 해석

#### Kinship Similarity (유전적 유사도)

- **범위**: -1 ~ 1 (1에 가까울수록 닮음)
- **권장 값**: 0.5 ~ 0.8
- **의미**: 
  - `Father`: 생성된 자녀가 아버지와 얼마나 닮았는지
  - `Mother`: 생성된 자녀가 어머니와 얼마나 닮았는지
  - `Average`: 두 값의 평균

#### LPIPS (시각적 유사도)

- **범위**: 0 ~ 1 (낮을수록 유사)
- **권장 값**: 0.3 이하
- **의미**: 생성된 자녀와 실제 자녀(Ground Truth) 간의 시각적 차이
- **주의**: Ground Truth 자녀 이미지가 있어야 측정 가능

#### FID (이미지 품질/다양성)

- **의미**: 생성된 이미지와 실제 이미지 분포 간의 거리
- **계산 방법**: 스크립트 실행 후 출력된 명령어 사용

```bash
pip install pytorch-fid
python -m pytorch_fid <실제_자녀_폴더> <생성된_이미지_폴더>
```

- **권장 값**: 50 이하 (낮을수록 좋음)

## 결과 파일

평가 완료 후 다음 파일들이 생성됩니다:

1. **생성된 자녀 이미지**: `--out_dir`에 저장
   - CSV 사용 시: `child_00000.png`, `child_00001.png`, ...
   - 폴더 구조 사용 시: `001_gen.png`, `002_gen.png`, ...

2. **평가 결과 텍스트**: `--out_dir/evaluation_results.txt`
   - 모든 지표의 수치가 텍스트로 저장됨

## 주의사항

1. **얼굴 정렬**: 입력 이미지는 자동으로 얼굴 정렬됩니다 (FFHQ 스타일)
2. **메모리**: GPU 메모리가 부족하면 배치 크기를 줄이거나 이미지 크기를 조정하세요
3. **속도**: 평가는 이미지당 약 1-2초 소요됩니다 (GPU 사용 시)
4. **Ground Truth**: LPIPS 측정을 위해서는 실제 자녀 이미지가 필요합니다

## 문제 해결

### 오류: "facenet-pytorch" 또는 "lpips" 모듈을 찾을 수 없음

```bash
pip install facenet-pytorch lpips
```

### 오류: 얼굴을 찾을 수 없음

- 입력 이미지에 얼굴이 명확히 보이는지 확인
- 이미지 품질이 너무 낮지 않은지 확인
- 정렬 실패 시 원본 이미지가 사용되므로 큰 문제는 없음

### 오류: 체크포인트에 s_dims가 없음

- 올바른 GeneX v2.0 체크포인트를 사용하는지 확인
- `train_v2.py`로 학습된 체크포인트인지 확인

## 참고

- KinStyle 논문: [링크]
- FaceNet (InceptionResnetV1): VGGFace2 사전 학습 모델 사용
- LPIPS: AlexNet 백본 사용

