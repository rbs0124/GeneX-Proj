# weight_config.py
# 가중치 설정 파일 - 이 파일만 수정하면 가중치를 쉽게 변경할 수 있습니다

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
W_IDENTITY = 0.3

# ============================================
# 단계적 학습 설정
# ============================================

# 단계적 학습 사용 여부
USE_PROGRESSIVE_TRAINING = True

# Identity Loss 시작 epoch (이 epoch 이후부터 Identity Loss 적용)
IDENTITY_START_EPOCH = 10

# Identity Loss 최대값 도달 epoch (이 epoch에서 최대 가중치 도달)
IDENTITY_MAX_EPOCH = 25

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
    }
}

# ============================================
# 사용 방법
# ============================================
# 1. 위의 W_LATENT, W_LPIPS, W_IDENTITY 값을 직접 수정
# 2. 또는 PRESETS에서 원하는 조합을 찾아서 위의 값에 복사
# 3. train.py를 실행하면 자동으로 이 파일의 가중치를 사용합니다

