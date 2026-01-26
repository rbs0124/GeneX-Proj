# create_validation_csv.py
# validation 폴더의 이미지들을 스캔하여 CSV 파일 생성

import os
import pandas as pd
from tqdm import tqdm
import argparse
from collections import defaultdict


def create_validation_mapping_file(validation_root_path, output_csv_path):
    """
    validation 폴더를 재귀적으로 스캔하여
    (아버지, 어머니, 자녀) 이미지 경로가 담긴 매핑 파일(CSV)을 생성합니다.
    
    Args:
        validation_root_path: validation 폴더의 최상위 경로
        output_csv_path: 생성될 CSV 파일 경로
    """
    print(f"[INFO] Validation 데이터셋 스캔을 시작합니다.")
    print(f"       대상 경로: {validation_root_path}")
    
    if not os.path.exists(validation_root_path):
        print(f"[ERROR] 경로가 존재하지 않습니다: {validation_root_path}")
        return
    
    # 가족별로 파일 경로를 임시 저장할 딕셔너리
    # key: 가족 폴더 경로, value: {'father': 경로, 'mother': 경로, 'children': [경로1, 경로2...]}
    families = defaultdict(lambda: {'children': []})
    
    # os.walk를 사용하여 모든 하위 폴더와 파일을 순회
    all_files = []
    for root, _, files in os.walk(validation_root_path):
        for filename in files:
            # 이미지 파일만 처리
            if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            all_files.append((root, filename))
    
    print(f"   발견된 이미지 파일: {len(all_files)}개")
    
    # 파일들을 정렬 (폴더 경로와 파일명 기준)
    all_files.sort(key=lambda x: (x[0], x[1]))
    
    # 파일들을 처리
    for root, filename in tqdm(all_files, desc="파일 처리 중"):
        basename, ext = os.path.splitext(filename)
        
        # 파일 이름이 8자리 숫자인 경우에만 처리
        if len(basename) == 8 and basename.isdigit():
            image_id = basename[:2]
            # 상대 경로로 저장 (validation_root_path 기준)
            rel_path = os.path.relpath(os.path.join(root, filename), validation_root_path)
            # Windows 경로를 Linux 스타일로 변환
            # validation_root_path를 기준으로 상대 경로 생성
            if 'validation-aligned' in validation_root_path:
                # 정렬된 이미지 경로
                full_path = './data/validation-aligned/' + rel_path.replace('\\', '/')
            else:
                # 원본 validation 경로
                full_path = './data/FF-Database/validation/validation/' + rel_path.replace('\\', '/')
            
            if image_id == '01':
                families[root]['father'] = full_path
            elif image_id == '02':
                families[root]['mother'] = full_path
            elif image_id >= '03':
                families[root]['children'].append(full_path)
    
    print("[INFO] 발견된 가족 데이터 처리 중...")
    family_triplets = []
    
    # 임시 저장된 딕셔너리를 최종 리스트 형태로 변환
    for family_path, members in tqdm(families.items(), desc="가족 데이터 조합 중"):
        if 'father' in members and 'mother' in members and members['children']:
            # 가족 ID 추출 (폴더 이름)
            family_id = os.path.basename(family_path) if os.path.basename(family_path) else os.path.basename(os.path.dirname(family_path))
            
            # 자녀 경로들을 정렬
            members['children'].sort()
            
            for child_path in members['children']:
                family_triplets.append({
                    'family_id': family_id,
                    'father_path': members['father'],
                    'mother_path': members['mother'],
                    'child_path': child_path
                })
    
    if not family_triplets:
        print("[ERROR] 유효한 가족 데이터를 하나도 찾지 못했습니다.")
        print("        다음을 확인하세요:")
        print("        1. validation 폴더 경로가 올바른지")
        print("        2. 파일 이름이 8자리 숫자 형식인지 (예: 01142221.png)")
        print("        3. 아버지(01), 어머니(02), 자녀(03 이상) 이미지가 모두 있는지")
        return
    
    # 리스트를 Pandas DataFrame으로 변환
    df = pd.DataFrame(family_triplets)
    
    # family_id, father_path, mother_path, child_path 순서로 정렬
    df = df.sort_values(by=['family_id', 'child_path']).reset_index(drop=True)
    
    # CSV 파일로 저장
    output_dir = os.path.dirname(output_csv_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    df.to_csv(output_csv_path, index=False)
    
    print("\n[SUCCESS] 스캔 완료!")
    print(f"[INFO] 총 {len(df)}개의 (부모-자녀) 쌍을 찾았습니다.")
    print(f"[INFO] 매핑 파일이 '{output_csv_path}' 경로에 저장되었습니다.")
    
    # 통계 정보
    print(f"\n[STATS] 통계:")
    print(f"       - 고유 가족 수: {df['family_id'].nunique()}")
    print(f"       - 아버지 이미지: {df['father_path'].nunique()}개")
    print(f"       - 어머니 이미지: {df['mother_path'].nunique()}개")
    print(f"       - 자녀 이미지: {df['child_path'].nunique()}개")
    
    # 샘플 출력
    print(f"\n[SAMPLE] 샘플 데이터 (처음 3개):")
    print(df.head(3).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="validation 폴더를 스캔하여 CSV 파일을 생성합니다."
    )
    parser.add_argument(
        '--validation_path',
        type=str,
        default='./data/FF-Database/validation/validation',
        help="validation 폴더 경로 (기본: ./data/FF-Database/validation/validation)"
    )
    parser.add_argument(
        '--output_path',
        type=str,
        default='./data/validation_map.csv',
        help="생성될 CSV 파일의 저장 경로 (기본: ./data/validation_map.csv)"
    )
    
    args = parser.parse_args()
    
    # 기존 CSV 파일 백업 여부 확인
    if os.path.exists(args.output_path):
        backup_path = args.output_path + '.backup'
        print(f"[WARNING] 기존 CSV 파일을 발견했습니다.")
        print(f"          백업 파일 생성: {backup_path}")
        import shutil
        shutil.copy2(args.output_path, backup_path)
    
    create_validation_mapping_file(args.validation_path, args.output_path)

