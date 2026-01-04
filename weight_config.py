# weight_config.py
# 모든 학습 설정 파일 - 이 파일만 수정하면 모든 옵션을 변경할 수 있습니다

# ============================================
# 학습 이어하기 (Resume) 설정
# ============================================

# 체크포인트에서 학습 재개 설정
# None: 새로 시작
# 'auto': 자동으로 최신 체크포인트 찾기 (best_mlp_phase1.pt 우선, 없으면 최신 epoch)
# 경로 지정: 특정 체크포인트 파일 경로 (예: './checkpoints/mlp_phase1_epoch_10.pt')
RESUME_FROM = 'auto'

# 예시:
# RESUME_FROM = None  # 새로 시작
# RESUME_FROM = 'auto'  # 자동으로 최신 체크포인트 찾기
# RESUME_FROM = './checkpoints/best_mlp_phase1.pt'  # 특정 체크포인트 사용
# RESUME_FROM = './checkpoints/mlp_phase1_epoch_10.pt'  # 특정 epoch 체크포인트 사용

# ============================================
# 손실 함수 가중치 설정
# ============================================

# W+ 공간 MSE 손실 가중치 (얼굴 구조 학습)
# 값이 클수록 부모의 얼굴 구조를 더 강하게 학습
W_LATENT = 3.0

# LPIPS 지각 손실 가중치 (이미지 품질)
# 값이 클수록 생성된 이미지의 품질이 향상
W_LPIPS = 1.0

# Identity 손실 가중치 (얼굴 유사도)
# 값이 클수록 부모와의 얼굴 유사도가 향상
# ⚠️ 주의: 5.0은 너무 높아서 모든 이미지가 비슷하게 생성됩니다!
# 권장값: 0.2~0.3 (다양성과 유사도의 균형)
W_IDENTITY = 0.5

# Triplet Loss 가중치 (부모-자녀 관계 학습 강화)
# 값이 클수록 부모 특징 반영이 강화됨
# 권장값: 0.5~1.5
W_TRIPLET = 1.5

# ============================================
# 단계적 학습 설정
# ============================================

# 단계적 학습 사용 여부
USE_PROGRESSIVE_TRAINING = True

# Identity Loss 시작 epoch (이 epoch 이후부터 Identity Loss 적용)
# 부모와 비슷하지 않으면 더 일찍 시작하세요 (5 또는 7)
IDENTITY_START_EPOCH = 3

# Identity Loss 최대값 도달 epoch (이 epoch에서 최대 가중치 도달)
# 더 빠르게 최대값에 도달하려면 이 값을 낮추세요 (20 또는 15)
IDENTITY_MAX_EPOCH = 12

# Triplet Loss 시작 epoch (초기에는 형태 학습 우선)
# 권장값: 5~10
TRIPLET_START_EPOCH = 2

# Triplet Loss margin (자녀가 부모들보다 가까워야 하는 최소 거리)
# 값이 클수록 더 엄격한 학습 (권장: 0.3~0.7)
TRIPLET_MARGIN = 0.6

# ============================================
# 학습 하이퍼파라미터
# ============================================

# Phase 1 학습 epoch 수 (MLP만 학습)
PHASE1_EPOCHS = 50

# Phase 1 학습률
PHASE1_LR = 1e-4

# Learning Rate Scheduler 설정
PHASE1_SCHEDULER_PATIENCE = 5  # 몇 epoch 동안 개선이 없으면 학습률 감소
PHASE1_SCHEDULER_FACTOR = 0.5  # 학습률 감소 비율

# Gradient Clipping (학습 안정화)
GRAD_CLIP = 1.0

# 재현성을 위한 시드
SEED = 42

# ============================================
# 데이터 및 배치 설정
# ============================================

# 이미지 크기
IMG_SIZE = 256

# 배치 사이즈 (GPU 환경에 따라 자동 조정되지만, 수동 설정도 가능)
# A100: 16~32, V100: 8, T4: 6, 일반 GPU: 4
BATCH_SIZE = 4  # 기본값 (자동 감지 시 덮어씌워짐)

# 검증 데이터 비율
VAL_SPLIT = 0.1

# 데이터 로더 워커 수 (GPU 환경에 따라 자동 조정)
NUM_WORKERS = 2  # 기본값 (자동 감지 시 덮어씌워짐)

# ============================================
# 다양성 및 생성 설정
# ============================================

# 학습 중 노이즈 추가로 다양성 확보
USE_TRAINING_NOISE = True

# 학습 중 latent에 추가할 노이즈 스케일 (0.0~0.1)
# 레이어별 노이즈를 사용하지 않을 때의 기본값
TRAINING_NOISE_SCALE = 0.05

# 레이어별로 다른 노이즈 스케일 사용
USE_LAYER_WISE_NOISE = True

# 고해상도 레이어(17) 노이즈 스케일 (세부사항)
LAYER_NOISE_SCALE_MIN = 0.02

# 저해상도 레이어(0) 노이즈 스케일 (구조)
LAYER_NOISE_SCALE_MAX = 0.1

# 학습 중 noise_mode를 'random'으로 사용 (다양성 증가, 안정성 감소)
USE_RANDOM_NOISE_MODE = False

# Training Style Mixing 사용 (학습 중 다양성 확보)
USE_TRAINING_STYLE_MIXING = True

# 학습 중 Style Mixing 확률 (0.0~1.0)
TRAINING_STYLE_MIXING_PROB = 0.3

# 동적 레이어 가중치 사용 (부모 조합에 따라 자동 조절)
USE_DYNAMIC_WEIGHTS = True

# Triplet Loss 사용 여부
USE_TRIPLET_LOSS = True

# ============================================
# 이미지 생성 설정
# ============================================

# Truncation psi 값 (0.5~1.0)
# 낮을수록 더 안정적이지만 덜 다양함
# 권장값: 0.7~0.9
TRUNCATION_PSI = 0.8

# ============================================
# 검증 및 저장 설정
# ============================================

# 검증 주기 (몇 epoch마다 검증할지)
VAL_EVERY = 1  # 매 epoch마다 검증

# 체크포인트 저장 주기 (몇 epoch마다 저장할지)
SAVE_EVERY = 5  # 5 epoch마다 저장

# 샘플 이미지 생성 주기 (몇 epoch마다 생성할지)
SAMPLE_EVERY = 1  # 매 epoch마다 생성

# 샘플 이미지 개수
NUM_SAMPLES = 4

# ============================================
# 빠른 테스트 모드
# ============================================

# 빠른 테스트 모드 활성화
# True: 빠른 테스트 (적은 데이터, 적은 epoch)
# False: 본격 학습
QUICK_TEST_MODE = False

# 빠른 테스트 시 사용할 최대 샘플 수
QUICK_TEST_MAX_SAMPLES = 1000

# 빠른 테스트 시 epoch 수
QUICK_TEST_EPOCHS = 10

# ============================================
# GPU 최적화 설정 (고급)
# ============================================

# Mixed Precision Training 사용 (FP16/BF16)
# GPU 환경에 따라 자동 조정되지만, 수동 설정도 가능
USE_MIXED_PRECISION = False  # 기본값 (자동 감지 시 덮어씌워짐)

# TensorFloat-32 사용 (A100 최적화)
USE_TF32 = True

# cuDNN 벤치마킹 (성능 향상)
USE_CUDNN_BENCHMARK = True

# ============================================
# 가중치 조합 프리셋 (참고용)
# ============================================
# 아래는 하이퍼파라미터 튜닝에서 사용된 조합들입니다.
# 원하는 조합의 값을 위의 W_LATENT, W_LPIPS, W_IDENTITY에 복사해서 사용하세요.

PRESETS = {
    'baseline': {
        'W_LATENT': 3.0,
        'W_LPIPS': 1.0,
        'W_IDENTITY': 0.1
    },
    'latent_heavy': {
        'W_LATENT': 4.0,
        'W_LPIPS': 1.0,
        'W_IDENTITY': 0.1
    },
    'latent_very_heavy': {
        'W_LATENT': 5.0,
        'W_LPIPS': 1.0,
        'W_IDENTITY': 0.05
    },
    'lpips_heavy': {
        'W_LATENT': 3.0,
        'W_LPIPS': 2.0,
        'W_IDENTITY': 0.1
    },
    'identity_heavy': {
        'W_LATENT': 3.0,
        'W_LPIPS': 1.0,
        'W_IDENTITY': 0.3
    },
    'balanced_1': {
        'W_LATENT': 2.5,
        'W_LPIPS': 1.5,
        'W_IDENTITY': 0.15
    },
    'balanced_2': {
        'W_LATENT': 3.0,
        'W_LPIPS': 1.5,
        'W_IDENTITY': 0.2
    },
    'identity_focused': {
        'W_LATENT': 2.0,
        'W_LPIPS': 1.0,
        'W_IDENTITY': 0.5
    },
    'triplet_focused': {
        'W_LATENT': 3.0,
        'W_LPIPS': 1.0,
        'W_IDENTITY': 0.3,
        'W_TRIPLET': 1.5
    },
    'diversity_focused': {
        'W_LATENT': 3.0,
        'W_LPIPS': 1.0,
        'W_IDENTITY': 0.2,
        'USE_TRAINING_STYLE_MIXING': True,
        'TRAINING_STYLE_MIXING_PROB': 0.5,
        'USE_LAYER_WISE_NOISE': True
    }
}

# ============================================
# 사용 방법
# ============================================
# 1. 위의 설정값들을 직접 수정하여 원하는 값으로 변경
# 2. 또는 PRESETS에서 원하는 조합을 찾아서 위의 값에 복사
# 3. train.py를 실행하면 자동으로 이 파일의 설정을 사용합니다
#
# 주요 조정 포인트:
# - 부모 특징 반영이 약하면: W_TRIPLET 증가, TRIPLET_MARGIN 조정
# - 이미지가 너무 비슷하면: W_IDENTITY 감소, USE_TRAINING_STYLE_MIXING 활성화
# - 학습이 불안정하면: GRAD_CLIP 증가, PHASE1_LR 감소
# - 다양성을 높이려면: TRAINING_STYLE_MIXING_PROB 증가, USE_LAYER_WISE_NOISE 활성화
