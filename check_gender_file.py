"""
새로 다운로드한 gender.npy 파일의 형태를 확인하는 스크립트
"""
import numpy as np
import os

# 파일 경로 설정
new_gender_path = './gender.npy'  # 새로 다운로드한 파일
old_gender_path = './pretrained_models/stylegan_ffhq_gender_w_boundary.npy'  # 기존 파일

print("="*60)
print("Gender Boundary 파일 비교 분석")
print("="*60)

# 1. 새 파일 확인
print("\n[1] 새로 다운로드한 파일 확인:")
print(f"   경로: {new_gender_path}")
if os.path.exists(new_gender_path):
    gender_new = np.load(new_gender_path)
    print(f"   [OK] 파일 존재")
    print(f"   형태(shape): {gender_new.shape}")
    print(f"   차원(ndim): {gender_new.ndim}")
    print(f"   데이터 타입: {gender_new.dtype}")
    print(f"   통계:")
    print(f"     - 평균: {np.mean(gender_new):.6f}")
    print(f"     - 표준편차: {np.std(gender_new):.6f}")
    print(f"     - 최소값: {np.min(gender_new):.6f}")
    print(f"     - 최대값: {np.max(gender_new):.6f}")
    print(f"     - Norm (L2): {np.linalg.norm(gender_new):.6f}")
    
    # 형태 변환 테스트
    print(f"\n   형태 변환 테스트:")
    if gender_new.ndim == 1:
        print(f"     - 1D 배열 감지: {gender_new.shape}")
        # (512,) -> (1, 1, 512) -> (1, 18, 512)로 확장
        if gender_new.shape[0] == 512:
            print(f"     - (512,) 형태로 보입니다. (1, 18, 512)로 확장 시도...")
            gender_expanded = np.tile(gender_new.reshape(1, 1, 512), (1, 18, 1))
            print(f"     - 확장 후 형태: {gender_expanded.shape}")
            print(f"     - 확장 후 Norm: {np.linalg.norm(gender_expanded):.6f}")
        elif gender_new.shape[0] == 9216:  # 18 * 512
            print(f"     - (9216,) 형태로 보입니다. (18, 512)로 재구성 시도...")
            gender_reshaped = gender_new.reshape(18, 512)
            print(f"     - 재구성 후 형태: {gender_reshaped.shape}")
            print(f"     - 재구성 후 Norm: {np.linalg.norm(gender_reshaped):.6f}")
    elif gender_new.ndim == 2:
        print(f"     - 2D 배열: {gender_new.shape}")
        if gender_new.shape == (18, 512):
            print(f"     - [OK] 이미 올바른 형태 (18, 512)")
        elif gender_new.shape == (1, 512):
            print(f"     - (1, 512) 형태. (18, 512)로 확장 시도...")
            gender_expanded = np.tile(gender_new, (18, 1))
            print(f"     - 확장 후 형태: {gender_expanded.shape}")
    elif gender_new.ndim == 3:
        print(f"     - 3D 배열: {gender_new.shape}")
        if gender_new.shape == (1, 18, 512):
            print(f"     - (1, 18, 512) 형태. squeeze(0) 적용...")
            gender_squeezed = gender_new.squeeze(0)
            print(f"     - squeeze 후 형태: {gender_squeezed.shape}")
else:
    print(f"   [ERROR] 파일이 없습니다: {new_gender_path}")
    gender_new = None

# 2. 기존 파일 확인
print("\n[2] 기존 파일 확인:")
print(f"   경로: {old_gender_path}")
if os.path.exists(old_gender_path):
    gender_old = np.load(old_gender_path)
    print(f"   [OK] 파일 존재")
    print(f"   형태(shape): {gender_old.shape}")
    print(f"   차원(ndim): {gender_old.ndim}")
    print(f"   데이터 타입: {gender_old.dtype}")
    print(f"   통계:")
    print(f"     - 평균: {np.mean(gender_old):.6f}")
    print(f"     - 표준편차: {np.std(gender_old):.6f}")
    print(f"     - 최소값: {np.min(gender_old):.6f}")
    print(f"     - 최대값: {np.max(gender_old):.6f}")
    print(f"     - Norm (L2): {np.linalg.norm(gender_old):.6f}")
else:
    print(f"   [WARNING] 파일이 없습니다: {old_gender_path}")
    gender_old = None

# 3. 비교 분석
print("\n[3] 비교 분석:")
if gender_new is not None and gender_old is not None:
    # 형태 정규화
    def normalize_shape(arr):
        """다양한 형태를 (18, 512)로 정규화"""
        if arr.ndim == 1:
            if arr.shape[0] == 512:
                # (512,) -> (18, 512)로 확장
                return np.tile(arr.reshape(1, 512), (18, 1))
            elif arr.shape[0] == 9216:  # 18 * 512
                return arr.reshape(18, 512)
        elif arr.ndim == 2:
            if arr.shape == (18, 512):
                return arr
            elif arr.shape == (1, 512):
                return np.tile(arr, (18, 1))
        elif arr.ndim == 3:
            if arr.shape == (1, 18, 512):
                return arr.squeeze(0)
        return arr
    
    gender_new_norm = normalize_shape(gender_new)
    gender_old_norm = normalize_shape(gender_old)
    
    print(f"   정규화 후 형태:")
    print(f"     - 새 파일: {gender_new_norm.shape}")
    print(f"     - 기존 파일: {gender_old_norm.shape}")
    
    if gender_new_norm.shape == gender_old_norm.shape:
        # 유사도 계산
        diff = gender_new_norm - gender_old_norm
        mse = np.mean(diff ** 2)
        cosine_sim = np.dot(gender_new_norm.flatten(), gender_old_norm.flatten()) / (
            np.linalg.norm(gender_new_norm) * np.linalg.norm(gender_old_norm)
        )
        
        print(f"\n   차이 분석:")
        print(f"     - MSE (평균 제곱 오차): {mse:.6f}")
        print(f"     - Cosine 유사도: {cosine_sim:.6f}")
        print(f"     - 차이의 Norm: {np.linalg.norm(diff):.6f}")
        
        if mse < 0.001:
            print(f"     - [OK] 두 파일이 거의 동일합니다!")
        elif cosine_sim > 0.9:
            print(f"     - [OK] 두 파일이 유사한 방향을 가리킵니다 (방향은 비슷하지만 크기가 다를 수 있음)")
        else:
            print(f"     - [WARNING] 두 파일이 다릅니다. 다른 학습 데이터로 만들어진 것 같습니다.")
    else:
        print(f"   [WARNING] 형태가 달라 직접 비교할 수 없습니다.")

# 4. 추천 사항
print("\n[4] 추천 사항:")
if gender_new is not None:
    # 최종 형태 확인
    final_shape = gender_new.shape
    if gender_new.ndim == 1:
        if gender_new.shape[0] == 512:
            final_shape = "(18, 512) - 확장 필요"
        elif gender_new.shape[0] == 9216:
            final_shape = "(18, 512) - reshape 필요"
    elif gender_new.ndim == 2 and gender_new.shape == (18, 512):
        final_shape = "(18, 512) - [OK] 바로 사용 가능"
    elif gender_new.ndim == 3 and gender_new.shape == (1, 18, 512):
        final_shape = "(18, 512) - squeeze 필요"
    
    print(f"   새 파일 최종 형태: {final_shape}")
    print(f"   inference.py의 load_gender_direction 함수는 (18, 512) 형태를 기대합니다.")
    
    if gender_new.shape == (18, 512) or (gender_new.ndim == 3 and gender_new.shape == (1, 18, 512)):
        print(f"   [OK] 새 파일을 바로 사용할 수 있습니다!")
    else:
        print(f"   [WARNING] 새 파일을 사용하려면 형태 변환이 필요합니다.")

print("\n" + "="*60)

