# models.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ============================================
# 보조 모듈: FiLM (Feature-wise Linear Modulation)
# ============================================
class FiLMLayer(nn.Module):
    """
    상대방의 특징을 조건(Condition)으로 받아 내 특징을 변조
    """
    def __init__(self, feature_dim):
        super().__init__()
        self.gamma = nn.Linear(feature_dim, feature_dim)
        self.beta = nn.Linear(feature_dim, feature_dim)
        
        # 초기화: Gamma는 0 근처(변화 없음), Beta는 0으로 시작
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)
    
    def forward(self, x, conditioning):
        """
        Args:
            x: 조절할 특징 [batch, feature_dim]
            conditioning: 조건 벡터 [batch, feature_dim]
        Returns:
            조절된 특징 [batch, feature_dim]
        """
        gamma = self.gamma(conditioning)
        beta = self.beta(conditioning)
        # 1 + gamma를 곱하여 초기 학습 시 원본 유지
        return x * (1 + gamma) + beta


# ============================================
# 보조 모듈: Per-Layer Processor
# ============================================
class LayerWiseProcessor(nn.Module):
    """
    단일 레이어(512차원)를 처리하는 블록
    각 스타일 레이어(Shape, Texture 등)를 독립적으로 학습합니다.
    """
    def __init__(self, input_dim=512, hidden_dim=512, dropout=0.1):
        super().__init__()
        # Residual Block 구조
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim),
            # 마지막 LayerNorm은 제거하여 StyleGAN 입력 분포 유지
        )
        # [핵심 수정] 가중치를 0으로 초기화하는 함수 호출
        self._init_weights()
        
    def _init_weights(self):
        """
        마지막 레이어의 가중치와 편향을 0으로 설정합니다.
        이렇게 하면 학습 초기에는 입력값이 그대로 출력(Residual=0)되어
        '아빠+아빠=아빠'가 보장됩니다.
        """
        # 마지막 Linear 레이어 가져오기
        last_layer = self.net[-1]
        
        # 가중치와 편향을 0으로 만듦
        nn.init.zeros_(last_layer.weight)
        if last_layer.bias is not None:
            nn.init.zeros_(last_layer.bias)
        
    def forward(self, x):
        return x + self.net(x)  # Skip Connection으로 학습 안정성 확보




# ============================================
# 메인 모델: InheritanceMLP (Optimized)
# ============================================
class InheritanceMLP(nn.Module):
    """
    StyleGAN2의 W+ 공간(18x512) 구조를 보존하는 상속 네트워크.
    Flatten 없이 레이어별로 처리하여 Disentanglement(특징 분리) 성능을 극대화함.
    """
    
    def __init__(self, 
                 num_layers=18, 
                 latent_dim=512, 
                 hidden_dim=512,
                 use_film=True,
                 use_attention=True,  # 호환성을 위해 유지하지만 사용하지 않음
                 dropout=0.1):
        super().__init__()
        
        self.num_layers = num_layers
        self.latent_dim = latent_dim
        self.use_film = use_film
        
        # 1. 레이어별 처리를 위한 모듈 리스트
        # 18개의 독립적인 네트워크를 생성하여 각 레이어의 역할을 침범하지 않음
        self.layer_processors = nn.ModuleList([
            LayerWiseProcessor(latent_dim, hidden_dim, dropout)
            for _ in range(num_layers)
        ])
        
        # 2. FiLM 레이어 (옵션)
        if use_film:
            self.film_modules = nn.ModuleList([
                FiLMLayer(latent_dim) for _ in range(num_layers)
            ])

        # 3. 융합 레이어 (Fusion)
        # 아빠와 엄마의 특징을 합치는 결정적 부분
        self.fusion_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim * 2, hidden_dim),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Linear(hidden_dim, latent_dim)
            ) for _ in range(num_layers)
        ])
        
        # 4. 학습 가능한 유전 가중치 (Learnable Gene Bias)
        # 레이어별로 아빠를 더 닮을지, 엄마를 더 닮을지 학습 (초기값 0)
        self.gene_bias = nn.Parameter(torch.randn(num_layers, 1))

    def forward(self, w_father, w_mother):
        """
        Args:
            w_father: [batch, 18, 512]
            w_mother: [batch, 18, 512]
        Returns:
            w_child:  [batch, 18, 512]
        """
        batch_size = w_father.size(0)
        outputs = []

        # 18개의 레이어를 순회하며 각각 처리 (병목 제거의 핵심)
        for i in range(self.num_layers):
            # [Batch, 512] 추출
            f_feat = w_father[:, i, :]
            m_feat = w_mother[:, i, :]
            
            # 1. FiLM 적용 (서로의 특징 교환)
            if self.use_film:
                # 아빠 특징에 엄마 정보를 조건으로 줌 (반대도 가능하지만 단순화)
                f_mod = self.film_modules[i](f_feat, m_feat)
                m_mod = self.film_modules[i](m_feat, f_feat)
            else:
                f_mod, m_mod = f_feat, m_feat

            # 2. 특징 융합 (Concatenation)
            combined = torch.cat([f_mod, m_mod], dim=1) # [Batch, 1024]
            child_base = self.fusion_layers[i](combined) # [Batch, 512]
            
            # 3. 잔차 학습 및 바이어스 적용
            # 기본적으로 부모의 가중 평균에서 시작하도록 유도 (학습 초기 안정성)
            bias = torch.sigmoid(self.gene_bias[i]) # 0~1 사이 값
            parent_avg = bias * f_feat + (1 - bias) * m_feat
            
            # 최종 레이어 출력: 부모 평균 + 모델이 학습한 변화량(Delta)
            child_feat = parent_avg + self.layer_processors[i](child_base)
            
            outputs.append(child_feat)

        # [Batch, 18, 512]로 다시 결합
        w_child = torch.stack(outputs, dim=1)
        
        return w_child


# ============================================
# 레거시 호환: 기존 Simple MLP (백업용)
# ============================================
class InheritanceMLPSimple(nn.Module):
    """
    기존의 단순한 MLP (레거시 호환용)
    기존 체크포인트 로드 시 사용 가능
    """
    
    def __init__(self):
        super().__init__()
        self.latent_shape = (18, 512)
        input_size = self.latent_shape[0] * self.latent_shape[1] * 2
        output_size = self.latent_shape[0] * self.latent_shape[1]
        
        self.net = nn.Sequential(
            nn.Linear(input_size, 4096),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(4096, 4096),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(4096, output_size)
        )
    
    def forward(self, w_father, w_mother):
        w_father_flat = w_father.reshape(w_father.size(0), -1)
        w_mother_flat = w_mother.reshape(w_mother.size(0), -1)
        combined_w = torch.cat((w_father_flat, w_mother_flat), dim=1)
        predicted_child_flat = self.net(combined_w)
        predicted_child_w = predicted_child_flat.reshape(predicted_child_flat.size(0), 18, 512)
        return predicted_child_w