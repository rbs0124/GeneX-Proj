# aligned.pt 학습 조건

## 📋 학습 개요

`aligned.pt`는 `train.py`를 사용하여 학습된 **Phase 1 모델**입니다.
W+ 공간에서 부모 얼굴을 융합하여 자녀 얼굴을 예측하는 `InheritanceMLP` 모델입니다.

---

## 🔧 학습 설정 (config.py 기준)

### 1. 기본 설정
- **이미지 크기**: 256x256
- **배치 크기**: 4
- **검증 데이터 비율**: 10% (VAL_SPLIT = 0.1)
- **DataLoader 워커**: 2

### 2. Phase 1 학습 설정
- **총 Epoch 수**: 50 (PHASE1_EPOCHS = 50)
- **학습률 (Learning Rate)**: 1e-4 (0.0001)
- **Optimizer**: Adam
- **Weight Decay**: 0.0

### 3. 학습률 스케줄러 (LR Scheduler)
- **타입**: ReduceLROnPlateau
- **Patience**: 5 epoch (5 epoch 동안 개선 없으면 LR 감소)
- **Factor**: 0.5 (LR을 절반으로 감소)

### 4. 손실 함수 가중치 (Loss Weights)
- **W_LATENT**: 3.0
  - W+ 공간 MSE 손실 가중치
  - 얼굴 구조 학습에 사용
  - 높을수록 부모의 구조적 특징을 더 많이 학습
  
- **W_LPIPS**: 1.0
  - LPIPS 지각 손실 가중치
  - 생성 이미지의 지각적 품질 향상
  - 높을수록 더 자연스러운 이미지 생성
  
- **W_IDENTITY**: 0.3
  - Identity 손실 가중치 (ArcFace 기반)
  - 부모 얼굴과의 유사도 측정
  - 높을수록 부모 특징 강화

### 5. 단계적 학습 (Progressive Training)
- **사용 여부**: True (USE_PROGRESSIVE_TRAINING = True)
- **Identity Loss 시작**: Epoch 10 (IDENTITY_START_EPOCH = 10)
- **Identity Loss 최대값 도달**: Epoch 25 (IDENTITY_MAX_EPOCH = 25)

**단계별 학습 전략**:
- **Epoch 0~10**: 형태 학습 (Identity Loss = 0.0)
  - Latent MSE와 LPIPS만 사용하여 기본 얼굴 구조 학습
  
- **Epoch 10~25**: 점진적 유사도 학습
  - Identity Loss 가중치가 0.0 → 0.3으로 선형 증가
  - 부모 얼굴과의 유사도 점진적 강화
  
- **Epoch 25~50**: 최대값 유지
  - Identity Loss 가중치 = 0.3 (최대값)
  - 모든 손실 함수를 균형있게 사용

### 6. 조기 종료 (Early Stopping)
- **Patience**: 7 epoch (EARLY_STOP_PATIENCE = 7)
- **조건**: 검증 손실이 7 epoch 동안 개선되지 않으면 학습 종료
- **기준**: 검증 손실 (Validation Loss) = Total Loss

### 7. 모델 아키텍처
- **MLP 은닉 차원**: 512 (MLP_HIDDEN_DIM = 512)
- **Dropout**: 0.1 (MLP_DROPOUT = 0.1)
- **FiLM 사용**: True (MLP_USE_FILM = True)
- **Attention 사용**: True (MLP_USE_ATTENTION = True)

### 8. 저장 및 검증 주기
- **검증 주기**: 매 1 epoch (VAL_EVERY = 1)
- **체크포인트 저장**: 매 5 epoch (SAVE_EVERY = 5)
- **샘플 이미지 생성**: 매 1 epoch (SAMPLE_EVERY = 1)
- **샘플 개수**: 4개 (NUM_SAMPLES = 4)

### 9. 기타 설정
- **Gradient Clipping**: 1.0 (GRAD_CLIP = 1.0)
- **Random Seed**: 42 (SEED = 42)
- **빠른 테스트 모드**: False (QUICK_TEST_MODE = False)
  - 전체 데이터셋 사용

---

## 📊 학습 과정

### 손실 함수 계산
```
Total Loss = W_LATENT * Latent_MSE + W_LPIPS * LPIPS_Loss + W_IDENTITY * Identity_Loss
```

### 학습 단계
1. **부모 이미지 인코딩**: e4e 인코더로 W+ latent 추출
2. **자녀 이미지 인코딩**: e4e 인코더로 실제 자녀 W+ latent 추출
3. **MLP 예측**: InheritanceMLP로 예측된 자녀 W+ latent 생성
4. **이미지 생성**: StyleGAN2 Generator로 이미지 생성
5. **손실 계산**: 예측 latent와 실제 latent 비교 + 생성 이미지 품질 평가
6. **역전파**: Gradient 계산 및 모델 업데이트

### 검증 과정
- 매 epoch마다 검증 데이터셋으로 평가
- 검증 손실이 개선되면 베스트 모델 저장 (`best_mlp_phase1.pt`)
- 조기 종료 조건 확인

---

## 💾 체크포인트 정보

### 저장되는 파일
- `best_mlp_phase1.pt`: 최고 성능 모델 (검증 손실 기준)
- `mlp_phase1_epoch_{N}.pt`: 주기적 체크포인트 (매 5 epoch)

### 체크포인트 내용
```python
{
    'epoch': int,                    # 현재 epoch
    'model_state_dict': dict,         # 모델 가중치
    'optimizer_state_dict': dict,    # Optimizer 상태
    'scheduler_state_dict': dict,    # LR Scheduler 상태
    'best_val_loss': float,          # 최고 검증 손실
    'patience_counter': int,          # 조기 종료 카운터
    'train_history': dict,            # 학습 기록
    'config': dict                    # 학습 설정
}
```

---

## 🔍 주요 특징

1. **단계적 학습**: 초기에는 형태 학습, 후반에는 유사도 학습
2. **다중 손실 함수**: 구조, 품질, 유사도를 모두 고려
3. **조기 종료**: 과적합 방지 및 학습 시간 단축
4. **학습률 조절**: 자동으로 학습률 감소하여 안정적 수렴

---

## 📝 참고사항

- `aligned.pt`는 수동으로 이름을 변경한 파일일 수 있습니다
- 원래 이름: `best_mlp_phase1.pt` 또는 `mlp_phase1_epoch_{N}.pt`
- 학습된 데이터셋: `data/ff_database_map.csv` (정렬된 얼굴 이미지)
- 사용된 사전 학습 모델:
  - e4e: `pretrained_models/e4e_ffhq_encode.pt`
  - StyleGAN2: `pretrained_models/ffhq.pkl`

