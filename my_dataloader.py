# dataloader.py - Enhanced Version

import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import os
import warnings


class FamilyDataset(Dataset):
    """
    가족 관계 데이터셋을 위한 커스텀 PyTorch Dataset 클래스.
    '아버지, 어머니, 자녀' 이미지 삼중항(triplet)을 반환합니다.
    
    개선사항:
    - 데이터 검증 및 필터링
    - 에러 처리 강화
    - 통계 정보 제공
    """
    
    def __init__(self, mapping_file_path, transform=None, validate_data=True):
        """
        초기화 함수
        
        Args:
            mapping_file_path (str): 'father_path', 'mother_path', 'child_path' 컬럼을 포함하는 CSV 파일 경로
            transform (callable, optional): 이미지에 적용할 torchvision 변환
            validate_data (bool): 초기화 시 데이터 유효성 검사 수행 여부
        """
        if not os.path.exists(mapping_file_path):
            raise FileNotFoundError(f"매핑 파일을 찾을 수 없습니다: {mapping_file_path}")
        
        # Colab 환경 자동 감지
        self.is_colab = os.path.exists('/content') or 'COLAB_GPU' in os.environ
        
        # 프로젝트 루트 경로 계산
        if self.is_colab:
            # Colab 환경: 절대 경로 사용
            self.project_root = '/content/GeneX-Proj'
        else:
            # 로컬 환경: CSV 파일 위치 기준
            self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(mapping_file_path)))
        
        self.mapping_df = pd.read_csv(mapping_file_path)
        self.transform = transform
        self.failed_indices = set()  # 로드 실패한 인덱스 기록
        
        # 필수 컬럼 확인
        required_columns = ['father_path', 'mother_path', 'child_path']
        missing_columns = [col for col in required_columns if col not in self.mapping_df.columns]
        if missing_columns:
            raise ValueError(f"CSV 파일에 필수 컬럼이 없습니다: {missing_columns}")
        
        # 경로 변환: Windows 스타일(\\) → Linux 스타일(/), 상대 경로 → 절대 경로
        self._normalize_paths()
        
        # 데이터 검증 (선택적)
        if validate_data:
            self._validate_dataset()
    
    def _normalize_paths(self):
        """CSV 파일의 경로를 정규화 (Windows → Linux, 상대 → 절대)"""
        path_columns = ['father_path', 'mother_path', 'child_path']
        
        for col in path_columns:
            if col in self.mapping_df.columns:
                self.mapping_df[col] = self.mapping_df[col].apply(self._normalize_single_path)
    
    def _normalize_single_path(self, path):
        """단일 경로를 정규화 (Colab 환경 호환)"""
        if pd.isna(path) or path == '':
            return path
        
        # Windows 스타일 경로 구분자(\\)를 Linux 스타일(/)로 변환
        path = path.replace('\\', '/')
        
        # 상대 경로 처리
        if path.startswith('./'):
            # ./data/... → 프로젝트 루트/data/...
            path = path[2:]  # './' 제거
            path = os.path.join(self.project_root, path)
        elif not os.path.isabs(path):
            # 상대 경로인 경우 (./ 없이 시작)
            path = os.path.join(self.project_root, path)
        
        # 정규화 (중복 구분자 제거 등)
        path = os.path.normpath(path)
        
        # Colab 환경에서는 항상 Linux 스타일(/) 사용
        if self.is_colab:
            path = path.replace(os.sep, '/')
        elif os.sep != '/':
            # 로컬 Windows 환경에서도 Linux 스타일로 통일 (호환성)
            path = path.replace(os.sep, '/')
        
        return path
    
    def _validate_dataset(self):
        """데이터셋의 모든 이미지 경로가 유효한지 검증"""
        print("데이터셋 검증 중...")
        invalid_rows = []
        
        for idx, row in self.mapping_df.iterrows():
            paths = [row['father_path'], row['mother_path'], row['child_path']]
            for path in paths:
                if not os.path.exists(path):
                    invalid_rows.append(idx)
                    break
        
        if invalid_rows:
            warnings.warn(f"{len(invalid_rows)}개의 유효하지 않은 데이터 발견. 해당 행 제거 중...")
            self.mapping_df = self.mapping_df.drop(invalid_rows).reset_index(drop=True)
        
        print(f"[OK] 검증 완료: {len(self.mapping_df)}개의 유효한 샘플")
    
    def __len__(self):
        """데이터셋의 전체 샘플 수를 반환"""
        return len(self.mapping_df)
    
    def __getitem__(self, idx):
        """
        주어진 인덱스(idx)에 해당하는 데이터 샘플(이미지 삼중항)을 반환
        
        Args:
            idx (int): 샘플 인덱스
            
        Returns:
            tuple: (father_image, mother_image, child_image) 또는 (None, None, None) if failed
        """
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        # 이전에 실패한 인덱스는 건너뛰기
        if idx in self.failed_indices:
            return None, None, None
        
        sample_info = self.mapping_df.iloc[idx]
        father_path = sample_info['father_path']
        mother_path = sample_info['mother_path']
        child_path = sample_info['child_path']
        
        try:
            # 이미지 로드
            father_image = Image.open(father_path).convert("RGB")
            mother_image = Image.open(mother_path).convert("RGB")
            child_image = Image.open(child_path).convert("RGB")
            
            # 변환 적용
            if self.transform:
                father_image = self.transform(father_image)
                mother_image = self.transform(mother_image)
                child_image = self.transform(child_image)
            
            return father_image, mother_image, child_image
            
        except Exception as e:
            # 데이터 로드 실패는 정확도에 직접적인 영향을 주므로 에러 발생
            error_msg = (
                f"이미지 로드 실패 (인덱스 {idx}):\n"
                f"  - 아버지: {father_path}\n"
                f"  - 어머니: {mother_path}\n"
                f"  - 자녀: {child_path}\n"
                f"  - 에러: {e}\n"
                f"\n데이터 로드 실패는 학습 정확도에 영향을 주므로 허용되지 않습니다. "
                f"파일 경로를 확인하고 매핑 파일을 재생성하세요."
            )
            raise FileNotFoundError(error_msg) from e
    
    def get_statistics(self):
        """데이터셋 통계 정보 반환"""
        stats = {
            'total_samples': len(self.mapping_df),
            'failed_loads': len(self.failed_indices),
            'valid_samples': len(self.mapping_df) - len(self.failed_indices)
        }
        
        if 'family_id' in self.mapping_df.columns:
            stats['unique_families'] = self.mapping_df['family_id'].nunique()
        
        return stats
    
    def print_statistics(self):
        """데이터셋 통계 출력"""
        stats = self.get_statistics()
        print("\n" + "="*50)
        print("데이터셋 통계")
        print("="*50)
        print(f"전체 샘플 수: {stats['total_samples']}")
        print(f"유효 샘플 수: {stats['valid_samples']}")
        if stats['failed_loads'] > 0:
            print(f"로드 실패: {stats['failed_loads']}")
        if 'unique_families' in stats:
            print(f"고유 가족 수: {stats['unique_families']}")
        print("="*50 + "\n")