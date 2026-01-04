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
    부모별 기여도를 동적으로 조절하는 FiLM 레이어.
    gamma(스케일)와 beta(시프트)를 학습하여 특징을 조절합니다.
    """
    def __init__(self, feature_dim):
        super().__init__()
        self.gamma = nn.Linear(feature_dim, feature_dim)
        self.beta = nn.Linear(feature_dim, feature_dim)
    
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
        return gamma * x + beta


# ============================================
# 보조 모듈: Layer-wise Processing Block
# ============================================
class LayerWiseBlock(nn.Module):
    """
    StyleGAN2의 18개 레이어를 개별적으로 처리하는 블록.
    각 레이어(512차원)를 독립적으로 변환합니다.
    """
    def __init__(self, latent_dim=512, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim)
        )
        # Residual connection을 위한 초기화
        self._init_weights()
    
    def _init_weights(self):
        """Xavier 초기화로 안정적인 학습 유도"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        """
        Args:
            x: [batch, latent_dim]
        Returns:
            [batch, latent_dim]
        """
        return x + self.net(x)  # Residual connection


# ============================================
# 보조 모듈: Attention-based Fusion
# ============================================
class AttentionFusion(nn.Module):
    """
    부모 두 명의 특징을 어텐션 메커니즘으로 융합.
    각 부모의 중요도를 학습합니다.
    """
    def __init__(self, feature_dim):
        super().__init__()
        self.query = nn.Linear(feature_dim, feature_dim)
        self.key = nn.Linear(feature_dim, feature_dim)
        self.value = nn.Linear(feature_dim, feature_dim)
        self.scale = math.sqrt(feature_dim)
    
    def forward(self, father, mother):
        """
        Args:
            father: [batch, feature_dim]
            mother: [batch, feature_dim]
        Returns:
            융합된 특징 [batch, feature_dim]
        """
        # 부모 두 명을 스택
        parents = torch.stack([father, mother], dim=1)  # [batch, 2, feature_dim]
        
        # Self-attention
        q = self.query(parents)  # [batch, 2, feature_dim]
        k = self.key(parents)
        v = self.value(parents)
        
        # Attention weights
        attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale  # [batch, 2, 2]
        attn = F.softmax(attn, dim=-1)
        
        # Weighted sum
        out = torch.matmul(attn, v)  # [batch, 2, feature_dim]
        
        # 평균으로 융합
        return out.mean(dim=1)  # [batch, feature_dim]


# ============================================
# 메인 모델: Enhanced InheritanceMLP
# ============================================
class InheritanceMLP(nn.Module):
    """
    개선된 상속 네트워크 (Enhanced Version)
    
    주요 개선사항:
    1. Layer-wise Processing: 18개 레이어를 개별 처리
    2. FiLM Gating: 부모별 기여도 동적 조절
    3. Attention Fusion: 부모 특징 지능적 융합
    4. Residual Connections: 깊은 네트워크 안정화
    5. LayerNorm & Dropout: 정규화 및 과적합 방지
    6. Probabilistic Output: 분포 학습으로 다양성 확보
    """
    
    def __init__(self, 
                 num_layers=18, 
                 latent_dim=512, 
                 hidden_dim=512,
                 use_film=True,
                 use_attention=True,
                 dropout=0.1):
        """
        Args:
            num_layers: StyleGAN2 레이어 수 (기본 18)
            latent_dim: 각 레이어의 차원 (기본 512)
            hidden_dim: 은닉층 차원
            use_film: FiLM 게이팅 사용 여부
            use_attention: 어텐션 융합 사용 여부
            dropout: 드롭아웃 비율
        """
        super().__init__()
        
        self.num_layers = num_layers
        self.latent_dim = latent_dim
        self.use_film = use_film
        self.use_attention = use_attention
        
        # 1. 부모 특징 인코더 (각 부모를 독립적으로 인코딩)
        self.father_encoder = self._build_encoder(hidden_dim, dropout)
        self.mother_encoder = self._build_encoder(hidden_dim, dropout)
        
        # 2. FiLM 레이어 (부모별 기여도 조절)
        if use_film:
            self.film_father = FiLMLayer(hidden_dim)
            self.film_mother = FiLMLayer(hidden_dim)
        
        # 3. Attention 융합
        if use_attention:
            self.attention_fusion = AttentionFusion(hidden_dim)
        
        # 4. Layer-wise 처리 블록 (18개 레이어 각각 처리)
        self.layer_processors = nn.ModuleList([
            LayerWiseBlock(latent_dim, hidden_dim, dropout) 
            for _ in range(num_layers)
        ])
        
        # 5. 글로벌 융합 네트워크
        fusion_input_dim = hidden_dim if use_attention else hidden_dim * 2
        self.global_fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # 6. 레이어별 디코더 (글로벌 특징 → 각 레이어의 잠재벡터)
        self.layer_decoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, latent_dim),
                nn.LayerNorm(latent_dim)
            )
            for _ in range(num_layers)
        ])
        
        # 7. 동적 레이어 가중치 예측기 (부모 조합에 따라 가중치 예측)
        self.layer_weight_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_layers),
            nn.Sigmoid()  # [0, 1] 범위로 제한
        )
        
        # 8. 학습 가능한 부모 가중치 (레이어별) - 기본값 (fallback)
        self.layer_parent_weights = nn.Parameter(torch.ones(num_layers) * 0.5)
        
        # 가중치 초기화
        self.apply(self._init_weights)
    
    def _build_encoder(self, hidden_dim, dropout):
        """부모 인코더 구축"""
        return nn.Sequential(
            nn.Linear(self.num_layers * self.latent_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True)
        )
    
    def _init_weights(self, m):
        """가중치 초기화"""
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
    
    def forward(self, w_father, w_mother, use_dynamic_weights=True, use_style_mixing=False, style_mixing_prob=0.0):
        """
        Args:
            w_father: [batch, 18, 512] 아버지 W+ 벡터
            w_mother: [batch, 18, 512] 어머니 W+ 벡터
            use_dynamic_weights: 동적 가중치 사용 여부 (기본: True)
            use_style_mixing: Style Mixing 사용 여부 (기본: False)
            style_mixing_prob: Style Mixing 확률 (0.0~1.0)
        Returns:
            예측된 자녀 W+ 벡터 [batch, 18, 512]
        """
        batch_size = w_father.size(0)
        
        # Step 1: 부모 특징 인코딩
        w_father_flat = w_father.reshape(batch_size, -1)
        w_mother_flat = w_mother.reshape(batch_size, -1)
        
        father_feat = self.father_encoder(w_father_flat)  # [batch, hidden_dim]
        mother_feat = self.mother_encoder(w_mother_flat)  # [batch, hidden_dim]
        
        # Step 2: FiLM 게이팅 (부모별 기여도 조절)
        if self.use_film:
            father_feat = self.film_father(father_feat, mother_feat)
            mother_feat = self.film_mother(mother_feat, father_feat)
        
        # Step 3: 부모 특징 융합
        if self.use_attention:
            fused_feat = self.attention_fusion(father_feat, mother_feat)
        else:
            fused_feat = torch.cat([father_feat, mother_feat], dim=1)
        
        # Step 4: 글로벌 융합
        global_feat = self.global_fusion(fused_feat)  # [batch, hidden_dim]
        
        # Step 5: 동적 레이어 가중치 예측 (부모 조합에 따라)
        if use_dynamic_weights:
            # [batch, num_layers] - 각 레이어별 아버지 기여도
            layer_weights = self.layer_weight_predictor(global_feat)  # [batch, num_layers]
        else:
            # 고정 가중치 사용 (fallback)
            layer_weights = torch.sigmoid(self.layer_parent_weights).unsqueeze(0).expand(batch_size, -1)
        
        # Step 6: 레이어별 디코딩
        layer_outputs = []
        for i in range(self.num_layers):
            # 글로벌 특징을 각 레이어의 잠재벡터로 변환
            layer_latent = self.layer_decoders[i](global_feat)  # [batch, latent_dim]
            
            # 부모의 해당 레이어 정보와 결합 (residual)
            # 동적 가중치 사용: 부모 조합에 따라 자동 조절
            w_f = layer_weights[:, i].unsqueeze(-1)  # [batch, 1] - 아버지 기여도
            w_m = 1 - w_f  # 어머니 기여도
            parent_layer = w_f * w_father[:, i, :] + w_m * w_mother[:, i, :]
            layer_latent = layer_latent + parent_layer
            
            # Layer-wise 처리
            layer_latent = self.layer_processors[i](layer_latent)
            layer_outputs.append(layer_latent)
        
        # [batch, num_layers, latent_dim]로 스택
        w_child_base = torch.stack(layer_outputs, dim=1)
        
        # Step 7: Style Mixing 적용 (옵션)
        if use_style_mixing and torch.rand(1).item() < style_mixing_prob:
            # 반대 조합도 생성
            w_child_reverse = self._forward_reverse(w_mother, w_father, use_dynamic_weights)
            # 랜덤한 레이어에서 자름
            cutoff = torch.randint(1, self.num_layers, (1,)).item()
            # 앞부분은 원래, 뒷부분은 반대 조합
            w_child_base = torch.cat([
                w_child_base[:, :cutoff, :],
                w_child_reverse[:, cutoff:, :]
            ], dim=1)
        
        return w_child_base
    
    def _forward_reverse(self, w_father, w_mother, use_dynamic_weights=True):
        """반대 조합 생성 (Style Mixing용)"""
        return self.forward(w_father, w_mother, use_dynamic_weights=use_dynamic_weights, 
                           use_style_mixing=False, style_mixing_prob=0.0)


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