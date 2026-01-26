"""
사용자가 제공한 코드로 gender.npy 파일 확인
"""
import numpy as np
import os

# 파일 경로 (사용자가 다운로드한 위치에 맞게 수정)
gender_file = 'gender.npy'

print("="*60)
print("Gender.npy 파일 형태 확인")
print("="*60)

if not os.path.exists(gender_file):
    print(f"\n[ERROR] 파일을 찾을 수 없습니다: {gender_file}")
    print("\n파일 위치 확인:")
    print("1. 현재 디렉토리 확인:")
    print(f"   현재 위치: {os.getcwd()}")
    print("\n2. 파일을 프로젝트 루트 폴더에 넣어주세요.")
    print("   또는 아래 코드에서 gender_file 경로를 수정하세요.")
    exit(1)

print(f"\n[OK] 파일 발견: {gender_file}")

# 사용자가 제공한 코드
gender_direction = np.load(gender_file)
print(f"\n원본 형태(shape): {gender_direction.shape}")
print(f"원본 차원(ndim): {gender_direction.ndim}")
print(f"데이터 타입: {gender_direction.dtype}")

# 만약 형태가 (512, )라면 -> (1, 18, 512)로 맞춰줘야 할 수 있습니다.
# 예시:
if gender_direction.ndim == 1:
    print(f"\n[1D 배열 감지]")
    print(f"  원본: {gender_direction.shape}")
    
    if gender_direction.shape[0] == 512:
        # (512,) -> (1, 1, 512) -> (1, 18, 512)로 확장
        print(f"  (512,) 형태로 보입니다. (1, 18, 512)로 확장...")
        gender_direction = gender_direction.reshape(1, 1, 512)
        print(f"  reshape(1, 1, 512) 후: {gender_direction.shape}")
        
        # (1, 18, 512)로 확장
        gender_direction = np.tile(gender_direction, (1, 18, 1))
        print(f"  tile(1, 18, 1) 후: {gender_direction.shape}")
        
        # 최종적으로 (18, 512)로 변환 (inference.py가 기대하는 형태)
        gender_direction = gender_direction.squeeze(0)
        print(f"  squeeze(0) 후 (최종): {gender_direction.shape}")
    elif gender_direction.shape[0] == 9216:  # 18 * 512
        print(f"  (9216,) 형태로 보입니다. (18, 512)로 재구성...")
        gender_direction = gender_direction.reshape(18, 512)
        print(f"  reshape(18, 512) 후: {gender_direction.shape}")
    else:
        print(f"  [WARNING] 예상치 못한 1D 형태: {gender_direction.shape[0]}")
        
elif gender_direction.ndim == 2:
    print(f"\n[2D 배열 감지]")
    print(f"  원본: {gender_direction.shape}")
    
    if gender_direction.shape == (18, 512):
        print(f"  [OK] 이미 올바른 형태 (18, 512)!")
    elif gender_direction.shape == (1, 512):
        print(f"  (1, 512) 형태. (18, 512)로 확장...")
        gender_direction = np.tile(gender_direction, (18, 1))
        print(f"  tile(18, 1) 후: {gender_direction.shape}")
    elif gender_direction.shape == (512, 1):
        print(f"  (512, 1) 형태. (18, 512)로 변환...")
        gender_direction = gender_direction.T  # (1, 512)
        gender_direction = np.tile(gender_direction, (18, 1))
        print(f"  변환 후: {gender_direction.shape}")
    else:
        print(f"  [WARNING] 예상치 못한 2D 형태: {gender_direction.shape}")
        
elif gender_direction.ndim == 3:
    print(f"\n[3D 배열 감지]")
    print(f"  원본: {gender_direction.shape}")
    
    if gender_direction.shape == (1, 18, 512):
        print(f"  (1, 18, 512) 형태. squeeze(0) 적용...")
        gender_direction = gender_direction.squeeze(0)
        print(f"  squeeze(0) 후: {gender_direction.shape}")
    elif gender_direction.shape == (18, 1, 512):
        print(f"  (18, 1, 512) 형태. squeeze(1) 적용...")
        gender_direction = gender_direction.squeeze(1)
        print(f"  squeeze(1) 후: {gender_direction.shape}")
    else:
        print(f"  [WARNING] 예상치 못한 3D 형태: {gender_direction.shape}")

# 최종 형태 확인
print(f"\n{'='*60}")
print(f"최종 형태: {gender_direction.shape}")
print(f"{'='*60}")

if gender_direction.shape == (18, 512):
    print(f"\n[OK] inference.py에서 바로 사용 가능한 형태입니다!")
    print(f"\n통계 정보:")
    print(f"  - 평균: {np.mean(gender_direction):.6f}")
    print(f"  - 표준편차: {np.std(gender_direction):.6f}")
    print(f"  - 최소값: {np.min(gender_direction):.6f}")
    print(f"  - 최대값: {np.max(gender_direction):.6f}")
    print(f"  - Norm (L2): {np.linalg.norm(gender_direction):.6f}")
    
    # 기존 파일과 비교
    old_file = './pretrained_models/stylegan_ffhq_gender_w_boundary.npy'
    if os.path.exists(old_file):
        print(f"\n기존 파일과 비교:")
        gender_old = np.load(old_file)
        print(f"  기존 파일 형태: {gender_old.shape}")
        
        # 기존 파일도 (18, 512)로 변환
        if gender_old.shape == (1, 512):
            gender_old = np.tile(gender_old, (18, 1))
        elif gender_old.ndim == 3:
            gender_old = gender_old.squeeze(0)
        
        if gender_old.shape == (18, 512):
            # 유사도 계산
            diff = gender_direction - gender_old
            mse = np.mean(diff ** 2)
            cosine_sim = np.dot(gender_direction.flatten(), gender_old.flatten()) / (
                np.linalg.norm(gender_direction) * np.linalg.norm(gender_old)
            )
            
            print(f"  - MSE: {mse:.6f}")
            print(f"  - Cosine 유사도: {cosine_sim:.6f}")
            
            if mse < 0.001:
                print(f"  [OK] 두 파일이 거의 동일합니다!")
            elif cosine_sim > 0.9:
                print(f"  [OK] 두 파일이 유사한 방향을 가리킵니다.")
            else:
                print(f"  [WARNING] 두 파일이 다릅니다.")
else:
    print(f"\n[WARNING] inference.py는 (18, 512) 형태를 기대합니다.")
    print(f"  현재 형태: {gender_direction.shape}")
    print(f"  위의 변환 코드를 사용하여 형태를 맞춰주세요.")

print(f"\n{'='*60}")

