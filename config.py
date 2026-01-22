"""
학습 설정 파일 (Training Configuration)
========================================
이 파일에서 모든 학습 관련 옵션과 가중치를 관리합니다.
필요에 따라 값을 수정하여 학습을 조절할 수 있습니다.
"""

import os
import torch


class TrainingConfig:
    """
    학습 관련 모든 설정을 담는 클래스
    """
    
    # ==========================================
    # 1. 경로 설정
    # ==========================================
    
    # Colab 환경 자동 감지
    IS_COLAB = os.path.exists('/content') or 'COLAB_GPU' in os.environ
    
    if IS_COLAB:
        # Colab 환경: 절대 경로 사용
        PROJECT_ROOT = '/content/GeneX-Proj'
        DATASET_MAP_PATH = '/content/GeneX-Proj/data/ff_database_map.csv'
        E4E_CHECKPOINT_PATH = '/content/GeneX-Proj/pretrained_models/e4e_ffhq_encode.pt'
        STYLEGAN2_CHECKPOINT_PATH = '/content/GeneX-Proj/pretrained_models/ffhq.pkl'
        OUTPUT_DIR = '/content/GeneX-Proj/checkpoints'
        SAMPLE_DIR = '/content/GeneX-Proj/generated_samples'
        LOG_DIR = '/content/GeneX-Proj/logs'
    else:
        # 로컬 환경: 상대 경로 사용
        PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
        DATASET_MAP_PATH = './data/ff_database_map.csv'
        E4E_CHECKPOINT_PATH = './pretrained_models/e4e_ffhq_encode.pt'
        STYLEGAN2_CHECKPOINT_PATH = './pretrained_models/ffhq.pkl'
        OUTPUT_DIR = './checkpoints'
        SAMPLE_DIR = './generated_samples'
        LOG_DIR = './logs'
    
    # ==========================================
    # 2. 데이터 설정
    # ==========================================
    
    IMG_SIZE = 256                    # 이미지 크기
    BATCH_SIZE = 4                    # 배치 크기 (8GB GPU: 4 권장, 6은 OOM 가능)
    VAL_SPLIT = 0.1                   # 검증 데이터 비율 (10%)
    NUM_WORKERS = 2                   # DataLoader 워커 수
    
    # ==========================================
    # 3. 디바이스 설정
    # ==========================================
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # ==========================================
    # 4. Phase 1 설정 (MLP만 학습)
    # ==========================================
    
    PHASE1_EPOCHS = 50                # Phase 1 총 epoch 수
    PHASE1_LR = 1e-4                  # Phase 1 학습률
    PHASE1_SCHEDULER_PATIENCE = 5     # Learning Rate Scheduler patience (5 epoch 개선 없으면 LR 감소)
    PHASE1_SCHEDULER_FACTOR = 0.5     # Learning Rate Scheduler factor (LR을 절반으로 감소)
    
    # ==========================================
    # 5. Phase 2 설정 (전체 미세조정) - 추후 구현
    # ==========================================
    
    PHASE2_EPOCHS = 100               # Phase 2 총 epoch 수
    PHASE2_LR_MLP = 1e-5              # Phase 2 MLP 학습률
    PHASE2_LR_ENCODER = 2e-7          # Phase 2 Encoder 학습률
    
    # ==========================================
    # 6. 손실 가중치 (Loss Weights)
    # ==========================================
    # ⭐ 가장 자주 조절하는 부분 ⭐
    # 각 손실의 중요도를 조절하여 학습 방향을 조정합니다.
    
    W_LATENT = 3.0                    # W+ 공간 MSE 손실 가중치 (얼굴 구조 학습)
                                      # 높을수록: 부모의 구조적 특징을 더 많이 학습
                                      # 낮을수록: 유연한 특징 결합
    
    W_LPIPS = 1.0                     # LPIPS 지각 손실 가중치 (이미지 품질)
                                      # 높을수록: 생성 이미지의 지각적 품질 향상
                                      # 낮을수록: 구조 학습에 더 집중
    
    W_IDENTITY = 0.3                  # Identity 손실 가중치 (얼굴 유사도)
                                      # 높을수록: 부모 얼굴과의 유사도 증가 (부모 특징 강화)
                                      # 낮을수록: 더 창의적인 자녀 얼굴 생성
    
    # ==========================================
    # 7. 단계적 학습 설정 (Progressive Training)
    # ==========================================
    
    USE_PROGRESSIVE_TRAINING = True   # 단계적 학습 사용 여부
    IDENTITY_START_EPOCH = 10         # Identity Loss 시작 epoch (0~10: 형태 학습)
    IDENTITY_MAX_EPOCH = 25           # Identity Loss 최대값 도달 epoch (10~25: 점진적 유사도 학습)
                                      # 25~50: 최대값 유지
    
    # ==========================================
    # 8. 학습 안정화 설정
    # ==========================================
    
    GRAD_CLIP = 1.0                   # Gradient clipping 값 (그래디언트 폭주 방지)
    SEED = 42                         # 재현성을 위한 시드
    
    # ==========================================
    # 9. 빠른 테스트 모드 (Quick Test Mode)
    # ==========================================
    
    QUICK_TEST_MODE = True            # True: 빠른 테스트, False: 본격 학습
    QUICK_TEST_MAX_SAMPLES = 1000     # 빠른 테스트 시 사용할 최대 샘플 수
    QUICK_TEST_EPOCHS = 25            # 빠른 테스트 시 epoch 수
    
    # ==========================================
    # 10. 검증 및 저장 설정
    # ==========================================
    
    VAL_EVERY = 1                     # 검증 주기 (매 N epoch마다 검증)
    SAVE_EVERY = 5                    # 체크포인트 저장 주기 (매 N epoch마다 저장)
    SAMPLE_EVERY = 1                  # 샘플 이미지 생성 주기 (매 N epoch마다 생성)
    NUM_SAMPLES = 4                   # 생성할 샘플 이미지 개수
    
    # ==========================================
    # 11. 조기 종료 설정 (Early Stopping)
    # ==========================================
    
    EARLY_STOP_PATIENCE = 7           # 조기 종료 patience (N epoch 동안 개선 없으면 종료)
    
    # ==========================================
    # 12. 체크포인트 재개 설정 (Resume)
    # ==========================================
    
    RESUME_FROM = 'auto'              # 체크포인트 재개 옵션
                                      # - None: 처음부터 새로 시작
                                      # - 'auto': 자동으로 최신 체크포인트 찾기 (best 우선, 없으면 최신 epoch)
                                      # - './checkpoints/best_mlp_phase1.pt': 특정 체크포인트 경로
                                      # - './checkpoints/mlp_phase1_epoch_10.pt': 특정 epoch 체크포인트
    
    # ==========================================
    # 13. MLP 모델 설정
    # ==========================================
    
    MLP_HIDDEN_DIM = 512              # MLP 은닉층 차원
    MLP_DROPOUT = 0.1                 # MLP Dropout 비율
    MLP_USE_FILM = True               # FiLM (Feature-wise Linear Modulation) 사용 여부
    MLP_USE_ATTENTION = True          # Attention 메커니즘 사용 여부
    
    # ==========================================
    # 유틸리티 메서드
    # ==========================================
    
    def get_val_every(self):
        """빠른 테스트 모드에 따른 검증 주기 반환"""
        return 3 if self.QUICK_TEST_MODE else self.VAL_EVERY
    
    def get_sample_every(self):
        """빠른 테스트 모드에 따른 샘플 생성 주기 반환"""
        return 5 if self.QUICK_TEST_MODE else self.SAMPLE_EVERY
    
    def get_phase1_epochs(self):
        """빠른 테스트 모드에 따른 Phase 1 epoch 수 반환"""
        return self.QUICK_TEST_EPOCHS if self.QUICK_TEST_MODE else self.PHASE1_EPOCHS
    
    def print_config(self):
        """현재 설정을 출력"""
        print("="*60)
        print("학습 설정 (Training Configuration)")
        print("="*60)
        print(f"경로 설정:")
        print(f"  - 데이터셋: {self.DATASET_MAP_PATH}")
        print(f"  - 출력 디렉토리: {self.OUTPUT_DIR}")
        print(f"\n데이터 설정:")
        print(f"  - 이미지 크기: {self.IMG_SIZE}x{self.IMG_SIZE}")
        print(f"  - 배치 크기: {self.BATCH_SIZE}")
        print(f"  - 검증 비율: {self.VAL_SPLIT*100}%")
        print(f"\nPhase 1 설정:")
        print(f"  - Epoch 수: {self.get_phase1_epochs()}")
        print(f"  - 학습률: {self.PHASE1_LR}")
        print(f"\n손실 가중치:")
        print(f"  - W_LATENT (구조): {self.W_LATENT}")
        print(f"  - W_LPIPS (품질): {self.W_LPIPS}")
        print(f"  - W_IDENTITY (유사도): {self.W_IDENTITY}")
        print(f"\n모델 설정:")
        print(f"  - MLP 은닉 차원: {self.MLP_HIDDEN_DIM}")
        print(f"  - MLP Dropout: {self.MLP_DROPOUT}")
        print(f"  - FiLM 사용: {self.MLP_USE_FILM}")
        print(f"  - Attention 사용: {self.MLP_USE_ATTENTION}")
        print(f"\n단계적 학습:")
        print(f"  - 사용 여부: {self.USE_PROGRESSIVE_TRAINING}")
        print(f"  - Identity 시작: Epoch {self.IDENTITY_START_EPOCH}")
        print(f"  - Identity 최대: Epoch {self.IDENTITY_MAX_EPOCH}")
        print(f"\n저장/검증 주기:")
        print(f"  - 검증: 매 {self.get_val_every()} epoch")
        print(f"  - 저장: 매 {self.SAVE_EVERY} epoch")
        print(f"  - 샘플: 매 {self.get_sample_every()} epoch")
        print(f"\n기타:")
        print(f"  - 조기 종료 patience: {self.EARLY_STOP_PATIENCE}")
        print(f"  - 체크포인트 재개: {self.RESUME_FROM}")
        print(f"  - 빠른 테스트 모드: {self.QUICK_TEST_MODE}")
        print("="*60)


# Config 클래스를 직접 export (다른 파일에서 Config()로 인스턴스 생성)
Config = TrainingConfig

