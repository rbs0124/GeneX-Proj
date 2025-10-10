# build_map.py (os.walk version)

import os
import pandas as pd
from tqdm import tqdm
import argparse
from collections import defaultdict


def create_mapping_file(dataset_root_path, output_csv_path):
    """
    복잡한 하위 폴더 구조를 가진 데이터셋을 재귀적으로 스캔하여
    (아버지, 어머니, 자녀) 이미지 경로가 담긴 매핑 파일(CSV)을 생성합니다.
    """
    print(f"데이터셋 재귀 탐색을 시작합니다. 대상 경로: {dataset_root_path}")

    # 가족별로 파일 경로를 임시 저장할 딕셔너리
    # key: 가족 폴더 경로, value: {'father': 경로, 'mother': 경로, 'children': [경로1, 경로2...]}
    families = defaultdict(lambda: {'children': []})

    # os.walk를 사용하여 모든 하위 폴더와 파일을 순회
    for root, _, files in tqdm(os.walk(dataset_root_path), desc="전체 폴더 스캔 중"):
        for filename in files:
            basename, ext = os.path.splitext(filename)

            # 파일 이름이 8자리 숫자인 경우에만 처리
            if len(basename) == 8 and basename.isdigit():
                image_id = basename[:2]
                full_path = os.path.join(root, filename)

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
            family_id = os.path.basename(family_path)  # 최종 폴더 이름을 가족 ID로 사용
            for child_path in members['children']:
                family_triplets.append({
                    'family_id': family_id,
                    'father_path': members['father'],
                    'mother_path': members['mother'],
                    'child_path': child_path
                })

    if not family_triplets:
        print("오류: 유효한 가족 데이터를 하나도 찾지 못했습니다. 폴더 구조나 파일 이름 규칙을 확인하세요.")
        return

    # 리스트를 Pandas DataFrame으로 변환
    df = pd.DataFrame(family_triplets)

    # CSV 파일로 저장
    df.to_csv(output_csv_path, index=False)

    print("\n스캔 완료!")
    print(f"총 {len(df)}개의 (부모-자녀) 쌍을 찾았습니다.")
    print(f"매핑 파일이 '{output_csv_path}' 경로에 저장되었습니다.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="데이터셋을 스캔하여 가족 관계 매핑 CSV 파일을 생성합니다.")
    parser.add_argument('--data_path', type=str, required=True, help="FF-Database의 최상위 폴더 경로")
    parser.add_argument('--output_path', type=str, default='./data/ff_database_map.csv', help="생성될 CSV 파일의 저장 경로")

    args = parser.parse_args()

    output_dir = os.path.dirname(args.output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    create_mapping_file(args.data_path, args.output_path)