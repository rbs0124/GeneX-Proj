# update_csv_for_aligned.py
# 정렬된 이미지 폴더를 스캔하여 새로운 CSV 파일 생성

import os
import pandas as pd
from tqdm import tqdm
from collections import defaultdict

def create_aligned_mapping_file(aligned_root_path, output_csv_path):
    """
    정렬된 이미지 폴더를 스캔하여 CSV 파일을 생성합니다.
    
    Args:
        aligned_root_path: 정렬된 이미지가 있는 최상위 폴더 (예: ./data/FF-Database-Aligned)
        output_csv_path: 생성될 CSV 파일 경로
    """
    print(f"정렬된 데이터셋 스캔을 시작합니다. 대상 경로: {aligned_root_path}")
    
    if not os.path.exists(aligned_root_path):
        print(f"❌ 오류: 경로가 존재하지 않습니다: {aligned_root_path}")
        return
    
    # 가족별로 파일 경로를 임시 저장할 딕셔너리
    families = defaultdict(lambda: {'children': []})
    
    # os.walk를 사용하여 모든 하위 폴더와 파일을 순회
    for root, _, files in tqdm(os.walk(aligned_root_path), desc="전체 폴더 스캔 중"):
        for filename in files:
            # 이미지 파일만 처리
            if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
                
            basename, ext = os.path.splitext(filename)
            
            # 파일 이름이 8자리 숫자인 경우에만 처리
            if len(basename) == 8 and basename.isdigit():
                image_id = basename[:2]
                # 상대 경로로 저장 (aligned_root_path 기준)
                rel_path = os.path.relpath(os.path.join(root, filename), aligned_root_path)
                # Windows 경로를 Linux 스타일로 변환
                full_path = './data/FF-Database-Aligned/' + rel_path.replace('\\', '/')
                
                if image_id == '01':
                    families[root]['father'] = full_path
                elif image_id == '02':
                    families[root]['mother'] = full_path
                elif image_id >= '03':
                    families[root]['children'].append(full_path)
    
    print("발견된 가족 데이터 처리 중...")
    family_triplets = []
    
    # 임시 저장된 딕셔너리를 최종 리스트 형태로 변환
    for family_path, members in tqdm(families.items(), desc="가족 데이터 조합 중"):
        if 'father' in members and 'mother' in members and members['children']:
            # 원본 폴더 구조에서 가족 ID 추출
            # 예: ./data/FF-Database-Aligned/Asia/Afghanistan family/0 -> 0
            family_id = os.path.basename(family_path)
            
            for child_path in members['children']:
                family_triplets.append({
                    'family_id': family_id,
                    'father_path': members['father'],
                    'mother_path': members['mother'],
                    'child_path': child_path
                })
    
    if not family_triplets:
        print("❌ 오류: 유효한 가족 데이터를 하나도 찾지 못했습니다.")
        print("   다음을 확인하세요:")
        print("   1. 정렬된 이미지 폴더 경로가 올바른지")
        print("   2. 파일 이름이 8자리 숫자 형식인지 (예: 01142221.png)")
        return
    
    # 리스트를 Pandas DataFrame으로 변환
    df = pd.DataFrame(family_triplets)
    
    # CSV 파일로 저장
    output_dir = os.path.dirname(output_csv_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    df.to_csv(output_csv_path, index=False)
    
    print("\n✅ 스캔 완료!")
    print(f"📊 총 {len(df)}개의 (부모-자녀) 쌍을 찾았습니다.")
    print(f"💾 매핑 파일이 '{output_csv_path}' 경로에 저장되었습니다.")
    
    # 통계 정보
    print(f"\n📈 통계:")
    print(f"   - 고유 가족 수: {df['family_id'].nunique()}")
    print(f"   - 아버지 이미지: {df['father_path'].nunique()}개")
    print(f"   - 어머니 이미지: {df['mother_path'].nunique()}개")
    print(f"   - 자녀 이미지: {df['child_path'].nunique()}개")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description="정렬된 이미지 폴더를 스캔하여 CSV 파일을 생성합니다."
    )
    parser.add_argument(
        '--aligned_path',
        type=str,
        default='./data/FF-Database-Aligned',
        help="정렬된 이미지가 있는 최상위 폴더 경로 (기본: ./data/FF-Database-Aligned)"
    )
    parser.add_argument(
        '--output_path',
        type=str,
        default='./data/ff_database_map.csv',
        help="생성될 CSV 파일의 저장 경로 (기본: ./data/ff_database_map.csv)"
    )
    
    args = parser.parse_args()
    
    # 기존 CSV 파일 백업 여부 확인
    if os.path.exists(args.output_path):
        backup_path = args.output_path + '.backup'
        print(f"⚠️  기존 CSV 파일을 발견했습니다.")
        print(f"   백업 파일 생성: {backup_path}")
        import shutil
        shutil.copy2(args.output_path, backup_path)
    
    create_aligned_mapping_file(args.aligned_path, args.output_path)

