# FID 계산 가이드

## 개요

FID (Fréchet Inception Distance)는 생성된 이미지와 실제 이미지 간의 품질을 측정하는 지표입니다. 낮을수록 좋습니다.

**FID 점수 해석:**
- **0 ~ 50**: 매우 좋은 품질 ✅
- **50 ~ 100**: 좋은 품질
- **100 ~ 200**: 보통 품질 ⚠️
- **200+**: 낮은 품질 ❌

## 사전 준비

### 1. pytorch-fid 설치

```bash
pip install pytorch-fid
```

또는 requirements.txt에 이미 포함되어 있으므로:

```bash
pip install -r requirements.txt
```

### 2. 평가 실행 (이미지 생성)

먼저 `evaluate_v2.py`를 실행하여 생성된 이미지를 준비합니다:

```bash
python evaluate_v2.py \
    --checkpoint ./checkpoints_v3_final/split_fusion_best.pt \
    --csv_path ./data/validation_aligned_map.csv \
    --out_dir ./output/evaluation_results
```

## FID 계산 방법

### 방법 1: 자동 계산 스크립트 사용 (권장)

`calculate_fid.py` 스크립트를 사용하면 자동으로 실제 이미지를 준비하고 FID를 계산합니다:

```bash
# 기본 사용 (CSV에서 실제 이미지 자동 복사)
python calculate_fid.py \
    --generated_dir ./output/evaluation_results \
    --csv_path ./data/validation_aligned_map.csv

# 실제 이미지 폴더 직접 지정
python calculate_fid.py \
    --real_dir ./data/validation-aligned \
    --generated_dir ./output/evaluation_results \
    --csv_path ./data/validation_aligned_map.csv

# 임시 폴더 정리 포함
python calculate_fid.py \
    --generated_dir ./output/evaluation_results \
    --csv_path ./data/validation_aligned_map.csv \
    --cleanup
```

### 방법 2: pytorch-fid 직접 사용

실제 이미지와 생성된 이미지를 각각 폴더에 준비한 후:

```bash
python -m pytorch_fid <실제_이미지_폴더> <생성된_이미지_폴더>
```

예시:

```bash
# 실제 자녀 이미지 폴더 준비 (수동)
# validation_aligned_map.csv의 child_path에 있는 이미지들을 하나의 폴더에 모으기

# FID 계산
python -m pytorch_fid ./data/validation-aligned ./output/evaluation_results
```

## 실제 이미지 폴더 준비 (수동 방법)

CSV 파일에서 실제 자녀 이미지 경로를 읽어서 하나의 폴더에 모아야 합니다:

```python
import pandas as pd
import shutil
import os

df = pd.read_csv('./data/validation_aligned_map.csv')
output_dir = './temp_real_images'
os.makedirs(output_dir, exist_ok=True)

for idx, row in df.iterrows():
    child_path = row['child_path']
    if child_path.startswith('./'):
        child_path = child_path[2:]
    
    # 파일명 생성
    family_id = row.get('family_id', idx)
    output_filename = f"{family_id}_{idx}.png"
    output_path = os.path.join(output_dir, output_filename)
    
    # 복사
    if os.path.exists(child_path):
        shutil.copy2(child_path, output_path)
```

## 전체 워크플로우

```bash
# 1. 평가 실행 (이미지 생성)
python evaluate_v2.py \
    --checkpoint ./checkpoints_v3_final/split_fusion_best.pt \
    --csv_path ./data/validation_aligned_map.csv \
    --out_dir ./output/evaluation_results

# 2. FID 계산
python calculate_fid.py \
    --generated_dir ./output/evaluation_results \
    --csv_path ./data/validation_aligned_map.csv \
    --cleanup

# 3. 결과 확인
# - 콘솔 출력에서 FID 점수 확인
# - ./output/evaluation_results/fid_score.txt 파일 확인
```

## 주의사항

1. **이미지 개수 일치**: 실제 이미지와 생성된 이미지의 개수가 같아야 정확한 비교가 가능합니다.

2. **이미지 형식**: PNG, JPG, JPEG 형식 모두 지원됩니다.

3. **계산 시간**: 이미지 개수에 따라 몇 분에서 수십 분이 걸릴 수 있습니다.
   - 100개: 약 1-2분
   - 500개: 약 5-10분
   - 1000개: 약 10-20분

4. **메모리**: Inception 모델을 사용하므로 GPU 메모리가 필요할 수 있습니다.

## 문제 해결

### pytorch-fid를 찾을 수 없음

```bash
pip install pytorch-fid
```

### 이미지 개수가 다름

- 생성된 이미지와 실제 이미지의 개수를 확인하세요
- CSV 파일의 모든 행에 대해 이미지가 생성되었는지 확인하세요

### FID 점수가 너무 높음 (200+)

- 모델 학습이 충분하지 않을 수 있습니다
- 데이터셋 품질을 확인하세요
- 나이 조절(`--age_factor`)을 적용해보세요

## 참고

- FID는 생성된 이미지의 **품질과 다양성**을 함께 측정합니다
- 낮은 FID는 생성된 이미지가 실제 이미지와 유사한 분포를 가진다는 의미입니다
- Kinship Similarity와 함께 사용하면 더 정확한 평가가 가능합니다

