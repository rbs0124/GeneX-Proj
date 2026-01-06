# test_dataloader_paths.py
# 데이터로더가 정렬된 이미지 경로를 올바르게 인식하는지 테스트

import os
import sys
import pandas as pd
from my_dataloader import FamilyDataset

def test_path_normalization():
    """경로 정규화 테스트"""
    print("="*60)
    print("데이터로더 경로 인식 테스트")
    print("="*60)
    
    csv_path = './data/ff_database_map.csv'
    
    if not os.path.exists(csv_path):
        print(f"❌ CSV 파일을 찾을 수 없습니다: {csv_path}")
        return
    
    # CSV 파일 읽기
    df = pd.read_csv(csv_path)
    print(f"\n📊 CSV 파일 로드 완료: {len(df)}개 행")
    
    # 첫 번째 행의 경로 확인
    first_row = df.iloc[0]
    print(f"\n📁 첫 번째 샘플 경로:")
    print(f"   Father: {first_row['father_path']}")
    print(f"   Mother: {first_row['mother_path']}")
    print(f"   Child:  {first_row['child_path']}")
    
    # 원본 경로가 존재하는지 확인
    print(f"\n🔍 원본 경로 존재 여부:")
    for col in ['father_path', 'mother_path', 'child_path']:
        path = first_row[col]
        exists = os.path.exists(path)
        print(f"   {col}: {exists} - {path}")
    
    # 데이터로더 초기화 (경로 정규화 테스트)
    print(f"\n🔄 데이터로더 초기화 중...")
    try:
        dataset = FamilyDataset(
            mapping_file_path=csv_path,
            transform=None,  # 변환 없이 테스트
            validate_data=True  # 검증 활성화
        )
        
        print(f"✅ 데이터로더 초기화 성공!")
        print(f"   유효한 샘플 수: {len(dataset)}")
        
        # 첫 번째 샘플 로드 테스트
        print(f"\n📸 첫 번째 샘플 로드 테스트...")
        try:
            father, mother, child = dataset[0]
            print(f"✅ 이미지 로드 성공!")
            print(f"   Father 이미지 크기: {father.size if father else 'None'}")
            print(f"   Mother 이미지 크기: {mother.size if mother else 'None'}")
            print(f"   Child 이미지 크기:  {child.size if child else 'None'}")
        except Exception as e:
            print(f"❌ 이미지 로드 실패: {e}")
            return False
        
        # 통계 정보
        dataset.print_statistics()
        
        return True
        
    except Exception as e:
        print(f"❌ 데이터로더 초기화 실패: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = test_path_normalization()
    
    if success:
        print("\n" + "="*60)
        print("✅ 모든 테스트 통과! 데이터로더가 정상적으로 작동합니다.")
        print("="*60)
    else:
        print("\n" + "="*60)
        print("❌ 테스트 실패. 경로 설정을 확인하세요.")
        print("="*60)
        sys.exit(1)

