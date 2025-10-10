# models.py

import torch
import torch.nn as nn


class InheritanceMLP(nn.Module):
    """
    두 부모의 잠재 벡터를 입력받아 자녀의 잠재 벡터를 예측하는
    MLP(다층 퍼셉트론) 기반의 상속 네트워크입니다.
    """

    def __init__(self):
        super().__init__()

        # StyleGAN2의 W+ 잠재 공간 형태 정의
        self.latent_shape = (18, 512)

        # 입력 크기: (18 * 512) * 2 (아버지 + 어머니)
        input_size = self.latent_shape[0] * self.latent_shape[1] * 2
        # 출력 크기: 18 * 512 (자녀)
        output_size = self.latent_shape[0] * self.latent_shape[1]

        # 신경망 정의 (입력 -> 중간층1 -> 중간층2 -> 출력)
        self.net = nn.Sequential(
            nn.Linear(input_size, 4096),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(4096, 4096),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(4096, output_size)
        )

    def forward(self, father_w, mother_w):
        """
        데이터의 순전파(forward pass)를 정의합니다.
        """
        # 입력 벡터들을 평탄화하고 이어 붙임
        batch_size = father_w.shape[0]
        combined_w = torch.cat(
            [father_w.view(batch_size, -1), mother_w.view(batch_size, -1)],
            dim=1
        )

        # MLP 네트워크 통과
        predicted_child_flat = self.net(combined_w)

        # 결과를 다시 StyleGAN의 W+ 형태로 재구성
        predicted_child_w = predicted_child_flat.view(batch_size, *self.latent_shape)

        return predicted_child_w