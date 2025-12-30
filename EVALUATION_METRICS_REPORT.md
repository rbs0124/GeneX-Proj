# 📊 GeneX 모델 성능 평가 지표 보고서

> **프로젝트**: GeneX - 부모 얼굴로부터 자녀 얼굴 생성 모델  
> **데이터셋**: FFHQ Family Database (8,557개 가족 단위)  
> **최종 업데이트**: 2025년 11월

---

## 📋 목차

1. [전체 데이터셋 평가 결과](#1-전체-데이터셋-평가-결과)
2. [하이퍼파라미터 튜닝 결과](#2-하이퍼파라미터-튜닝-결과)
3. [각 설정별 상세 결과](#3-각-설정별-상세-결과)
4. [평가 지표 설명](#4-평가-지표-설명)
5. [문제점 및 개선 방안](#5-문제점-및-개선-방안)

---

## 1. 전체 데이터셋 평가 결과

### 📈 최종 평가 (전체 8,557개 샘플)

| 지표 | 값 | 상태 |
|------|-----|------|
| **평가 샘플 수** | 8,557 | ✅ |
| **ArcFace 유사도 (Pred vs Real)** | **0.159** | ⚠️ 낮음 |
| **ArcFace 유사도 (Pred vs Father)** | 0.089 | ⚠️ 낮음 |
| **ArcFace 유사도 (Pred vs Mother)** | 0.109 | ⚠️ 낮음 |
| **ArcFace 유사도 (Real vs Father)** | 0.545 | ✅ 정상 |
| **ArcFace 유사도 (Real vs Mother)** | 0.588 | ✅ 정상 |
| **Latent Distance (Pred vs Midpoint)** | 4.514 | ✅ 양호 |
| **Latent Distance (Real vs Midpoint)** | 8.174 | ✅ 참고용 |
| **Latent Distance (Pred vs Real)** | 6.778 | ⚠️ 개선 필요 |
| **FID Score** | **92.16** | ⚠️ 높음 (개선 필요) |

### 🔍 분석

- **문제점**: 생성된 자녀 얼굴이 실제 자녀와의 유사도가 매우 낮음 (0.159)
- **원인 추정**: 모델이 평균적인 얼굴만 생성하고 있음
- **참고**: 실제 자녀는 부모와 0.5~0.6 수준의 유사도를 보임 (정상 범위)

---

## 2. 하이퍼파라미터 튜닝 결과

### 🏆 최고 성능: Baseline 조합

| 순위 | 조합명 | Pred vs Real | FID | Pred vs Midpoint | 가중치 설정 |
|------|--------|--------------|-----|------------------|-------------|
| 🥇 **1위** | **baseline** | **0.1816** | 101.85 | 3.7920 | W_LATENT=3.0, W_LPIPS=1.0, W_IDENTITY=0.1 |
| 🥈 2위 | lpips_heavy | 0.1729 | 109.90 | 3.6711 | W_LATENT=2.0, W_LPIPS=2.0, W_IDENTITY=0.1 |
| 🥉 3위 | identity_heavy | 0.1728 | 113.68 | 3.4201 | W_LATENT=3.0, W_LPIPS=1.0, W_IDENTITY=0.3 |
| 4위 | balanced_1 | 0.1687 | 110.55 | 3.4910 | W_LATENT=2.5, W_LPIPS=1.5, W_IDENTITY=0.15 |
| 5위 | latent_heavy | 0.1654 | 101.05 | 3.9965 | W_LATENT=5.0, W_LPIPS=0.5, W_IDENTITY=0.1 |

### 📝 튜닝 실험 설정

- **학습 데이터**: 1,000개 샘플 (전체의 11.7%)
- **학습 Epoch**: 10 epoch
- **평가 샘플**: 200개
- **목적**: 빠른 가중치 조합 비교 (최종 모델 학습 전 튜닝 단계)

---

## 3. 각 설정별 상세 결과

### 3.1 Baseline 조합 (최고 성능) 🥇

**가중치 설정:**
- `W_LATENT = 3.0` (얼굴 구조 학습)
- `W_LPIPS = 1.0` (이미지 품질)
- `W_IDENTITY = 0.1` (얼굴 유사도)

**평가 결과 (200개 샘플):**

| 지표 | 값 |
|------|-----|
| ArcFace 유사도 (Pred vs Real) | **0.1816** ⭐ |
| ArcFace 유사도 (Pred vs Father) | 0.1148 |
| ArcFace 유사도 (Pred vs Mother) | 0.1325 |
| ArcFace 유사도 (Real vs Father) | 0.5265 |
| ArcFace 유사도 (Real vs Mother) | 0.5764 |
| Latent Distance (Pred vs Midpoint) | 3.7920 |
| Latent Distance (Real vs Midpoint) | 8.2758 |
| Latent Distance (Pred vs Real) | 7.4958 |
| FID Score | 101.85 |

**특징:**
- ✅ 가장 높은 Pred vs Real 유사도
- ✅ 균형잡힌 가중치 설정
- ⚠️ FID 점수는 중간 수준 (개선 필요)

---

### 3.2 LPIPS Heavy 조합 🥈

**가중치 설정:**
- `W_LATENT = 2.0`
- `W_LPIPS = 2.0` (이미지 품질 강조)
- `W_IDENTITY = 0.1`

**평가 결과 (200개 샘플):**

| 지표 | 값 |
|------|-----|
| ArcFace 유사도 (Pred vs Real) | 0.1729 |
| ArcFace 유사도 (Pred vs Father) | 0.1080 |
| ArcFace 유사도 (Pred vs Mother) | 0.1284 |
| Latent Distance (Pred vs Midpoint) | **3.6711** ⭐ (가장 낮음) |
| Latent Distance (Pred vs Real) | 7.8296 |
| FID Score | 109.90 |

**특징:**
- ✅ Latent distance가 가장 낮음
- ⚠️ FID 점수가 높고 Pred vs Real은 baseline보다 낮음

---

### 3.3 Identity Heavy 조합 🥉

**가중치 설정:**
- `W_LATENT = 3.0`
- `W_LPIPS = 1.0`
- `W_IDENTITY = 0.3` (얼굴 유사도 강조)

**평가 결과 (200개 샘플):**

| 지표 | 값 |
|------|-----|
| ArcFace 유사도 (Pred vs Real) | 0.1728 |
| ArcFace 유사도 (Pred vs Father) | 0.1133 |
| ArcFace 유사도 (Pred vs Mother) | 0.1279 |
| Latent Distance (Pred vs Midpoint) | 3.4201 |
| Latent Distance (Pred vs Real) | 7.8446 |
| FID Score | **113.68** ⚠️ (가장 높음) |

**특징:**
- ✅ Identity Loss 강조로 유사도 학습에 집중
- ⚠️ FID 점수가 가장 높아 이미지 품질이 낮음

---

### 3.4 Balanced 1 조합

**가중치 설정:**
- `W_LATENT = 2.5`
- `W_LPIPS = 1.5`
- `W_IDENTITY = 0.15`

**평가 결과 (200개 샘플):**

| 지표 | 값 |
|------|-----|
| ArcFace 유사도 (Pred vs Real) | 0.1687 |
| ArcFace 유사도 (Pred vs Father) | 0.0992 |
| ArcFace 유사도 (Pred vs Mother) | 0.1179 |
| Latent Distance (Pred vs Midpoint) | 3.4910 |
| Latent Distance (Pred vs Real) | 7.9863 |
| FID Score | 110.55 |

**특징:**
- ⚠️ baseline보다 모든 지표에서 낮은 성능
- 추가 튜닝 필요

---

### 3.5 Latent Heavy 조합

**가중치 설정:**
- `W_LATENT = 5.0` (얼굴 구조 학습 강조)
- `W_LPIPS = 0.5`
- `W_IDENTITY = 0.1`

**평가 결과 (200개 샘플):**

| 지표 | 값 |
|------|-----|
| ArcFace 유사도 (Pred vs Real) | 0.1654 |
| ArcFace 유사도 (Pred vs Father) | 0.0997 |
| ArcFace 유사도 (Pred vs Mother) | 0.1177 |
| Latent Distance (Pred vs Midpoint) | 3.9965 |
| Latent Distance (Pred vs Real) | **7.3245** ⭐ (가장 낮음) |
| FID Score | **101.05** ⭐ (가장 낮음) |

**특징:**
- ✅ FID 점수가 가장 낮음 (101.05)
- ✅ 생성 vs 실제 거리가 가장 낮음
- ⚠️ Pred vs Real이 가장 낮아 유사도가 떨어짐

---

## 4. 평가 지표 설명

### 4.1 ArcFace Similarity (얼굴 유사도)

**설명**: ArcFace 모델을 사용한 얼굴 유사도 측정 (0~1 범위)

- **0.0 ~ 0.3**: 매우 낮은 유사도
- **0.3 ~ 0.5**: 낮은 유사도
- **0.5 ~ 0.7**: 중간 유사도 ✅ (정상 범위)
- **0.7 ~ 1.0**: 높은 유사도

**측정 항목:**
- `pred_vs_real`: 생성된 자녀 vs 실제 자녀 얼굴
- `pred_vs_father`: 생성된 자녀 vs 아버지 얼굴
- `pred_vs_mother`: 생성된 자녀 vs 어머니 얼굴
- `real_vs_father`: 실제 자녀 vs 아버지 얼굴 (참고용)
- `real_vs_mother`: 실제 자녀 vs 어머니 얼굴 (참고용)

### 4.2 FID Score (Fréchet Inception Distance)

**설명**: 생성 이미지의 품질 평가 (낮을수록 좋음)

- **0 ~ 50**: 매우 좋은 품질 ✅
- **50 ~ 100**: 좋은 품질
- **100 ~ 200**: 보통 품질 ⚠️
- **200+**: 낮은 품질

**현재 상태**: 92~113 범위 (개선 필요)

### 4.3 Latent Distance (잠재 공간 거리)

**설명**: W+ 잠재 공간에서의 거리 측정 (낮을수록 좋음)

**측정 항목:**
- `pred_vs_midpoint`: 생성된 자녀가 부모 중점에서 얼마나 떨어져 있는지
- `real_vs_midpoint`: 실제 자녀가 부모 중점에서 얼마나 떨어져 있는지 (참고용)
- `pred_vs_real_distance`: 생성된 자녀와 실제 자녀 간의 거리

---

## 5. 문제점 및 개선 방안

### 🚨 현재 주요 문제점

1. **낮은 얼굴 유사도**
   - 생성 vs 실제: 0.159 (목표: 0.5 이상)
   - 생성 vs 부모: 0.09~0.11 (목표: 0.3 이상)

2. **평균적인 얼굴 생성**
   - 모든 샘플이 비슷하게 생김
   - 부모의 특징을 제대로 반영하지 못함

3. **높은 FID 점수**
   - 92~113 범위 (목표: 50 이하)

### 💡 개선 방안

#### 1. Identity Loss 가중치 증가 ✅ (적용 완료)
- **변경**: `W_IDENTITY = 0.1` → `W_IDENTITY = 0.3`
- **목적**: 부모 얼굴 특징 학습 강화

#### 2. 모델 다양성 확보
- **방법**: Noise injection 추가
- **목적**: 같은 부모에서도 다양한 자녀 생성

#### 3. 학습 연장
- **현재**: 21 epoch
- **권장**: 50 epoch 이상
- **이유**: 더 많은 학습으로 부모 특징 학습 강화

#### 4. 데이터 증강
- **방법**: 부모 이미지 변형 (회전, 밝기 조절 등)
- **목적**: 모델의 일반화 성능 향상

#### 5. Progressive Training 강화
- **현재**: Identity Loss가 10 epoch부터 시작
- **개선**: 더 빠른 시작 또는 더 긴 ramp-up

---

## 📌 요약

### 최적 가중치 조합
```
W_LATENT = 3.0
W_LPIPS = 1.0
W_IDENTITY = 0.3  (0.1에서 증가)
```

### 현재 성능
- **ArcFace 유사도**: 0.159 (목표: 0.5+)
- **FID 점수**: 92.16 (목표: 50 이하)
- **상태**: ⚠️ 개선 필요

### 다음 단계
1. ✅ Identity Loss 가중치 증가 (0.3)
2. 🔄 새로 학습 시작 (RESUME_FROM = None)
3. 📈 50 epoch 이상 학습
4. 🔍 주기적 샘플 확인 및 조정

---

**문서 생성일**: 2025년 11월  
**마지막 업데이트**: 2025년 11월 23일

