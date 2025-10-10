# dataloader.py

import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import os

class FamilyDataset(Dataset):
    """
    가족 관계 데이터셋을 위한 커스텀 PyTorch Dataset 클래스.
    '아버지, 어머니, 자녀' 이미지 삼중항(triplet)을 반환합니다.
    """
    def __init__(self, mapping_file_path, transform=None):
        """
        초기화 함수
        Args:
            mapping_file_path (string): 'father_path', 'mother_path', 'child_path' 컬럼을 포함하는 CSV 파일 경로.
            transform (callable, optional): 이미지에 적용할 torchvision 변환(transform).
        """
        if not os.path.exists(mapping_file_path):
            raise FileNotFoundError(f"매핑 파일을 찾을 수 없습니다: {mapping_file_path}")
        self.mapping_df = pd.read_csv(mapping_file_path)
        self.transform = transform

    def __len__(self):
        """데이터셋의 전체 샘플 수를 반환합니다."""
        return len(self.mapping_df)

    def __getitem__(self, idx):
        """
        주어진 인덱스(idx)에 해당하는 데이터 샘플(이미지 삼중항)을 반환합니다.
        """
        if torch.is_tensor(idx):
            idx = idx.tolist()

        sample_info = self.mapping_df.iloc[idx]
        father_path = sample_info['father_path']
        mother_path = sample_info['mother_path']
        child_path = sample_info['child_path']

        try:
            father_image = Image.open(father_path).convert("RGB")
            mother_image = Image.open(mother_path).convert("RGB")
            child_image = Image.open(child_path).convert("RGB")
        except FileNotFoundError as e:
            print(f"이미지 파일을 불러오는 데 실패했습니다: {e}")
            return None, None, None

        if self.transform:
            father_image = self.transform(father_image)
            mother_image = self.transform(mother_image)
            child_image = self.transform(child_image)

        return father_image, mother_image, child_image