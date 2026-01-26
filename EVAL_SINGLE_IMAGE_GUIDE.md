# 단일 이미지 평가 가이드

## 개요

`eval_single_image.py`는 **한 가족 쌍(부모 + 생성된 자녀)**에 대한 평가를 수행하는 스크립트입니다.

### 측정 지표

1. **Kinship Score (혈연 유사도)**
   - 생성된 자녀가 부모와 얼마나 닮았는지 측정
   - FaceNet 기반 Cosine Similarity 사용
   - 점수 범위: -1.0 ~ 1.0 (높을수록 좋음)
   - **0.3 이상이면 성공적**으로 간주

2. **LPIPS (화질 유사도)** - 선택사항
   - 생성된 자녀와 실제 자녀(Ground Truth) 간의 시각적 유사도
   - 실제 자녀 사진이 있을 때만 측정 가능
   - 점수 범위: 0.0 ~ 무한대 (낮을수록 좋음)
   - **0.2 이하면 매우 좋음**

### FID는 측정 불가

FID는 **여러 이미지의 통계**를 비교하는 지표이므로, 단일 이미지 쌍에서는 측정할 수 없습니다.

## 사용 방법

### 1. 기본 사용 (Kinship Score만)

```bash
python eval_single_image.py \
    --father_path ./data/father.jpg \
    --mother_path ./data/mother.jpg \
    --generated_child_path ./output/child.png
```

### 2. 실제 자녀 사진 포함 (LPIPS 측정)

```bash
python eval_single_image.py \
    --father_path ./data/father.jpg \
    --mother_path ./data/mother.jpg \
    --generated_child_path ./output/child.png \
    --real_child_path ./data/real_child.jpg
```

### 3. Colab에서 사용

```python
# Colab 셀에서
!python eval_single_image.py \
    --father_path /content/GeneX-Proj/father.png \
    --mother_path /content/GeneX-Proj/mother.png \
    --generated_child_path /content/GeneX-Proj/child.png
```

## 점수 해석

### Kinship Score (혈연 유사도)

- **> 0.4**: 매우 높음 - 부모님을 정말 많이 닮았습니다! ✅
- **0.3 ~ 0.4**: 높음 - 가족으로 보일 만큼 닮았습니다 ✅
- **0.2 ~ 0.3**: 보통 - 어느 정도 유전적 특징이 있습니다 ⚠️
- **< 0.2**: 낮음 - 유전적 특징이 적습니다 ❌

### LPIPS (화질 유사도)

- **< 0.1**: 매우 좋음 - 거의 동일한 수준 ✅
- **0.1 ~ 0.2**: 좋음 - 매우 유사함 ✅
- **0.2 ~ 0.3**: 보통 - 어느 정도 유사함 ⚠️
- **> 0.3**: 낮음 - 차이가 큼 ❌

## 전체 워크플로우 예시

```bash
# 1. 이미지 생성 (inference)
python inference_v2.py \
    --father_path ./data/father.jpg \
    --mother_path ./data/mother.jpg \
    --checkpoint ./checkpoints_v3_final/split_fusion_best.pt \
    --out_image ./output/child.png

# 2. 단일 이미지 평가
python eval_single_image.py \
    --father_path ./data/father.jpg \
    --mother_path ./data/mother.jpg \
    --generated_child_path ./output/child.png
```

## Colab 셀 예시

```python
# ========== [셀] 단일 이미지 평가 ==========
import os

# 파일 경로 설정
FATHER_PATH = "/content/GeneX-Proj/father.png"
MOTHER_PATH = "/content/GeneX-Proj/mother.png"
GEN_CHILD_PATH = "/content/GeneX-Proj/child.png"
REAL_CHILD_PATH = None  # 실제 자녀 사진이 있으면 경로 입력

# 평가 실행
!python eval_single_image.py \
    --father_path {FATHER_PATH} \
    --mother_path {MOTHER_PATH} \
    --generated_child_path {GEN_CHILD_PATH} \
    --real_child_path {REAL_CHILD_PATH if REAL_CHILD_PATH else ""}
```

## 주의사항

1. **이미지 형식**: PNG, JPG, JPEG 모두 지원
2. **이미지 크기**: 자동으로 256x256으로 리사이즈됨
3. **GPU 사용**: CUDA가 사용 가능하면 자동으로 GPU 사용
4. **라이브러리**: `facenet-pytorch`와 `lpips`가 필요합니다

## 문제 해결

### 라이브러리 오류

```bash
pip install facenet-pytorch lpips
```

### 이미지를 찾을 수 없음

- 파일 경로가 올바른지 확인
- 절대 경로 사용 권장 (특히 Colab에서)

### 점수가 낮게 나옴

- 이미지 품질 확인
- 얼굴이 제대로 보이는지 확인
- 나이 조절(`--age_factor`) 적용 고려

## 참고

- 이 스크립트는 **단일 이미지 쌍**에 대한 평가입니다
- **여러 이미지**에 대한 평가는 `evaluate_v2.py`를 사용하세요
- **FID 계산**은 `calculate_fid.py`를 사용하세요 (여러 이미지 필요)

