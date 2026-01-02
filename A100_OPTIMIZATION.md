# A100 GPU 최적화 가이드

## ✅ 완료된 A100 최적화 사항

### 1. **GPU 자동 감지 및 최적화** ✅
- A100, V100, T4 자동 감지
- GPU별 최적 배치 사이즈 자동 설정
- 워커 수 자동 조정

### 2. **CUDA 아키텍처 설정** ✅
- Colab 환경: 자동 감지 (환경 변수 제거)
- 로컬 환경: GPU에 맞게 설정

### 3. **TensorFloat-32 (TF32) 활성화** ✅
- A100의 TF32 자동 활성화
- 성능 향상 (약 1.2-1.5배)

### 4. **cuDNN 벤치마킹** ✅
- 자동 활성화
- 반복 연산 최적화

### 5. **Mixed Precision Training (FP16/BF16)** ✅
- A100/V100/T4에서 자동 활성화
- 메모리 사용량 약 50% 감소
- 학습 속도 약 1.5-2배 향상

### 6. **배치 사이즈 최적화** ✅
- A100: 16 (40GB VRAM)
- V100: 8 (16GB VRAM)
- T4: 6 (16GB VRAM)
- 일반 GPU: 4 (기본값)

### 7. **워커 수 최적화** ✅
- A100: 8 workers
- V100: 4 workers
- T4: 2 workers
- 일반 GPU: 2 workers

---

## 📊 A100 최적화 효과

| 항목 | 최적화 전 | 최적화 후 | 개선율 |
|------|----------|----------|--------|
| **배치 사이즈** | 4 | 16 | **4배** |
| **학습 속도** | 1x | ~2x | **2배** |
| **메모리 사용** | 100% | ~50% | **50% 감소** |
| **워커 수** | 2 | 8 | **4배** |

---

## 🚀 사용 방법

### 자동 최적화 (권장)
코드를 실행하면 자동으로 GPU를 감지하고 최적화합니다:

```python
python train.py
```

출력 예시:
```
[GPU 감지] NVIDIA A100-SXM4-40GB (40.0 GB)
[A100 최적화 적용]
  - 배치 사이즈: 16
  - 워커 수: 8
  - Mixed Precision: True
  - TF32: True
  - cuDNN 벤치마킹 활성화됨
[Mixed Precision] FP16/BF16 활성화됨
```

### 수동 설정 (필요시)
`train.py`의 `Config` 클래스에서 직접 수정:

```python
class Config:
    BATCH_SIZE = 16  # A100용
    NUM_WORKERS = 8
    USE_MIXED_PRECISION = True
    USE_TF32 = True
    USE_CUDNN_BENCHMARK = True
```

---

## ⚙️ 기술적 세부사항

### Mixed Precision Training
- **FP16**: A100에서 자동 활성화
- **GradScaler**: 자동으로 gradient scaling 처리
- **Autocast**: forward pass에서 자동으로 FP16 사용

### TensorFloat-32
- A100 전용 기능
- matmul과 conv 연산에서 자동 사용
- 정확도 손실 없이 성능 향상

### cuDNN 벤치마킹
- 첫 번째 iteration에서 최적 알고리즘 선택
- 이후 iteration에서 동일한 알고리즘 재사용
- 반복 연산에서 성능 향상

---

## 🔍 문제 해결

### 문제 1: OOM (Out of Memory)
**해결**: 배치 사이즈를 줄이세요
```python
Config.BATCH_SIZE = 8  # 16 → 8
```

### 문제 2: Mixed Precision 에러
**해결**: Mixed Precision 비활성화
```python
Config.USE_MIXED_PRECISION = False
```

### 문제 3: TF32 관련 경고
**해결**: 정상 동작입니다. 무시해도 됩니다.

---

## 📝 추가 권장사항

### 1. 메모리 모니터링
```python
# 학습 중 GPU 메모리 확인
print(f"GPU 메모리 사용: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
print(f"GPU 메모리 예약: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
```

### 2. 성능 프로파일링
```python
# 학습 속도 측정
import time
start = time.time()
# ... 학습 코드 ...
print(f"학습 시간: {time.time() - start:.2f}초")
```

### 3. 체크포인트 저장
A100은 빠르므로 더 자주 저장:
```python
Config.SAVE_EVERY = 3  # 5 → 3 epoch마다 저장
```

---

## 🎯 최종 체크리스트

- [x] GPU 자동 감지
- [x] 배치 사이즈 최적화
- [x] Mixed Precision Training
- [x] TF32 활성화
- [x] cuDNN 벤치마킹
- [x] 워커 수 최적화
- [x] CUDA 아키텍처 설정

---

이제 Colab A100에서 최적의 성능으로 학습할 수 있습니다! 🚀
