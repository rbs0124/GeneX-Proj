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

    def forward(self, w_father, w_mother):
        # 입력된 w+ 벡터들을 .reshape()을 사용해 일렬로 펼칩니다.
        w_father_flat = w_father.reshape(w_father.size(0), -1)
        w_mother_flat = w_mother.reshape(w_mother.size(0), -1)

        # 펼쳐진 두 벡터를 하나로 합칩니다.
        combined_w = torch.cat((w_father_flat, w_mother_flat), dim=1)

        # MLP 네트워크를 통과시킵니다.
        predicted_child_flat = self.net(combined_w)

        # 결과를 다시 .reshape()을 사용해 w+ 벡터의 원래 모양으로 복원합니다.
        predicted_child_w = predicted_child_flat.reshape(predicted_child_flat.size(0), 18, 512)

        return predicted_child_w