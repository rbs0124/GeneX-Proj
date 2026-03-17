"""
calculate_fid.py
================
GeneX 모델의 FID (Fréchet Inception Distance) 자동 계산 스크립트

사용법:
    python calculate_fid.py \
        --real_dir ./data/validation-aligned \
        --generated_dir ./output/evaluation_results \
        --csv_path ./data/validation_aligned_map.csv
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import os
import sys
import argparse
import pandas as pd
from pathlib import Path
import shutil
import subprocess
from tqdm import tqdm

def prepare_real_images(csv_path, output_dir, data_root="."):
    """
    CSV 파일에서 실제 자녀 이미지 경로를 읽어서 임시 폴더에 복사
    
    Args:
        csv_path: validation_aligned_map.csv 경로
        output_dir: 실제 이미지를 복사할 임시 폴더
        data_root: CSV 내 경로의 루트 디렉토리
    """
    print(f"[1/3] 실제 자녀 이미지 준비 중...")
    
    if not os.path.exists(csv_path):
        print(f"❌ 오류: CSV 파일을 찾을 수 없습니다: {csv_path}")
        return None
    
    df = pd.read_csv(csv_path)
    
    # 출력 디렉토리 생성
    os.makedirs(output_dir, exist_ok=True)
    
    copied_count = 0
    skipped_count = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="이미지 복사 중"):
        child_path = row['child_path']
        
        # 경로 보정
        if child_path.startswith('./'):
            child_path = child_path[2:]
        
        full_path = os.path.join(data_root, child_path) if data_root != "." else child_path
        full_path = full_path.replace('\\', '/')
        
        if not os.path.exists(full_path):
            skipped_count += 1
            continue
        
        # 파일명 생성 (family_id_idx.png)
        family_id = row.get('family_id', idx)
        output_filename = f"{family_id}_{idx}.png"
        output_path = os.path.join(output_dir, output_filename)
        
        # 복사
        try:
            shutil.copy2(full_path, output_path)
            copied_count += 1
        except Exception as e:
            print(f"⚠️  복사 실패: {full_path} -> {e}")
            skipped_count += 1
    
    print(f"  ✅ 복사 완료: {copied_count}개")
    if skipped_count > 0:
        print(f"  ⚠️  스킵: {skipped_count}개")
    
    return output_dir if copied_count > 0 else None


def count_images(directory):
    """디렉토리 내 이미지 파일 개수 세기"""
    if not os.path.exists(directory):
        return 0
    
    image_extensions = ('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG')
    count = 0
    for ext in image_extensions:
        count += len(list(Path(directory).glob(f'*{ext}')))
    return count


def calculate_fid_with_pytorch_fid(real_dir, generated_dir, batch_size=50, device='cuda'):
    """
    pytorch-fid를 사용하여 FID 계산
    
    Args:
        real_dir: 실제 이미지 폴더
        generated_dir: 생성된 이미지 폴더
        batch_size: 배치 크기 (메모리 부족 시 줄이기, 기본: 50)
        device: 사용할 디바이스 ('cuda' 또는 'cpu', 기본: 'cuda')
    """
    print(f"\n[2/3] FID 계산 준비 중...")
    
    # 이미지 개수 확인
    real_count = count_images(real_dir)
    generated_count = count_images(generated_dir)
    
    print(f"  실제 이미지: {real_count}개")
    print(f"  생성된 이미지: {generated_count}개")
    
    if real_count == 0:
        print("❌ 오류: 실제 이미지가 없습니다.")
        return None
    
    if generated_count == 0:
        print("❌ 오류: 생성된 이미지가 없습니다.")
        return None
    
    if real_count != generated_count:
        print(f"⚠️  경고: 이미지 개수가 다릅니다 (실제: {real_count}, 생성: {generated_count})")
        print(f"   최소 개수로 계산합니다: {min(real_count, generated_count)}")
    
    print(f"\n[3/3] pytorch-fid로 FID 계산 중...")
    print(f"  실제 이미지 폴더: {real_dir}")
    print(f"  생성된 이미지 폴더: {generated_dir}")
    print(f"  배치 크기: {batch_size}")
    print(f"  디바이스: {device}")
    print(f"  (이 작업은 몇 분 걸릴 수 있습니다...)")
    
    try:
        # pytorch-fid 실행 (배치 크기 및 디바이스 옵션 추가)
        cmd = ['python', '-m', 'pytorch_fid', real_dir, generated_dir, '--batch-size', str(batch_size)]
        if device == 'cpu':
            cmd.append('--device')
            cmd.append('cpu')
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )
        
        # 출력에서 FID 값 추출
        output = result.stdout + result.stderr
        print("\n" + "="*60)
        print("FID 계산 결과:")
        print("="*60)
        print(output)
        
        # FID 값 파싱 (출력 형식: "FID: 123.45" 또는 "FID score: 123.45")
        fid_value = None
        for line in output.split('\n'):
            if 'FID' in line and any(char.isdigit() for char in line):
                # 숫자 추출
                import re
                numbers = re.findall(r'\d+\.?\d*', line)
                if numbers:
                    fid_value = float(numbers[0])
                    break
        
        if fid_value is not None:
            print(f"\n✅ FID Score: {fid_value:.2f}")
            
            # FID 해석
            print("\n📊 FID 점수 해석:")
            if fid_value < 50:
                print(f"   {fid_value:.2f} - 매우 좋은 품질 ✅")
            elif fid_value < 100:
                print(f"   {fid_value:.2f} - 좋은 품질")
            elif fid_value < 200:
                print(f"   {fid_value:.2f} - 보통 품질 ⚠️")
            else:
                print(f"   {fid_value:.2f} - 낮은 품질 ❌")
            
            return fid_value
        else:
            print("⚠️  FID 값을 파싱할 수 없습니다. 위 출력을 확인하세요.")
            return None
            
    except subprocess.CalledProcessError as e:
        print(f"❌ 오류: pytorch-fid 실행 실패")
        print(f"   에러 메시지: {e.stderr}")
        
        # CUDA out of memory 에러 감지
        if "CUDA out of memory" in e.stderr or "out of memory" in e.stderr.lower():
            print(f"\n💡 GPU 메모리 부족 감지!")
            print(f"   해결 방법:")
            print(f"   1. 배치 크기를 더 줄여서 재시도: --batch_size 10 또는 --batch_size 5")
            print(f"   2. CPU로 실행: --device cpu (느리지만 메모리 문제 없음)")
            print(f"   3. 다른 프로그램을 종료하여 GPU 메모리 확보")
        else:
            print(f"\n💡 해결 방법:")
            print(f"   1. pytorch-fid가 설치되어 있는지 확인: pip install pytorch-fid")
            print(f"   2. 이미지 폴더 경로가 올바른지 확인")
        return None
    except FileNotFoundError:
        print(f"❌ 오류: pytorch-fid를 찾을 수 없습니다.")
        print(f"\n💡 설치 방법:")
        print(f"   pip install pytorch-fid")
        return None


def main():
    parser = argparse.ArgumentParser(
        description="GeneX 모델의 FID (Fréchet Inception Distance) 자동 계산",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  # 기본 사용 (evaluate_v2.py 실행 후)
  python calculate_fid.py \\
      --real_dir ./data/validation-aligned \\
      --generated_dir ./output/evaluation_results \\
      --csv_path ./data/validation_aligned_map.csv

  # 임시 폴더 사용 (실제 이미지 자동 복사)
  python calculate_fid.py \\
      --generated_dir ./output/evaluation_results \\
      --csv_path ./data/validation_aligned_map.csv \\
      --temp_real_dir ./temp_real_images

  # 데이터 루트 지정
  python calculate_fid.py \\
      --real_dir ./data/validation-aligned \\
      --generated_dir ./output/evaluation_results \\
      --csv_path ./data/validation_aligned_map.csv \\
      --data_root /path/to/data
        """
    )
    
    parser.add_argument("--real_dir", type=str, default=None,
                        help="실제 자녀 이미지가 있는 폴더 (또는 --csv_path로 자동 준비)")
    parser.add_argument("--generated_dir", type=str, required=True,
                        help="생성된 자녀 이미지 폴더 (evaluate_v2.py의 --out_dir)")
    parser.add_argument("--csv_path", type=str, default="./data/validation_aligned_map.csv",
                        help="CSV 매핑 파일 경로 (실제 이미지 경로 포함)")
    parser.add_argument("--temp_real_dir", type=str, default="./temp_real_images",
                        help="실제 이미지를 복사할 임시 폴더 (--real_dir 미지정 시 사용)")
    parser.add_argument("--data_root", type=str, default=".",
                        help="CSV 내 이미지 경로의 루트 디렉토리 (기본: 현재 디렉토리)")
    parser.add_argument("--cleanup", action="store_true",
                        help="계산 후 임시 폴더 삭제 (--temp_real_dir 사용 시)")
    parser.add_argument("--batch_size", type=int, default=50,
                        help="배치 크기 (GPU 메모리 부족 시 줄이기, 기본: 50, 권장: 10-20)")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"],
                        help="사용할 디바이스 (기본: cuda, 메모리 부족 시: cpu)")
    
    args = parser.parse_args()
    
    print("="*60)
    print("GeneX FID 계산 도구")
    print("="*60)
    
    # 실제 이미지 폴더 준비
    if args.real_dir and os.path.exists(args.real_dir):
        # 직접 지정된 폴더 사용
        real_dir = args.real_dir
        print(f"[INFO] 실제 이미지 폴더 사용: {real_dir}")
    else:
        # CSV에서 이미지 경로를 읽어서 임시 폴더에 복사
        print(f"[INFO] CSV 파일에서 실제 이미지 경로를 읽어 임시 폴더에 복사합니다...")
        real_dir = prepare_real_images(args.csv_path, args.temp_real_dir, args.data_root)
        
        if real_dir is None:
            print("❌ 오류: 실제 이미지를 준비할 수 없습니다.")
            sys.exit(1)
    
    # 생성된 이미지 폴더 확인
    if not os.path.exists(args.generated_dir):
        print(f"❌ 오류: 생성된 이미지 폴더가 없습니다: {args.generated_dir}")
        print(f"   먼저 evaluate_v2.py를 실행하여 이미지를 생성하세요.")
        sys.exit(1)
    
    # FID 계산
    fid_value = calculate_fid_with_pytorch_fid(real_dir, args.generated_dir, 
                                               batch_size=args.batch_size, 
                                               device=args.device)
    
    # 임시 폴더 정리
    if args.cleanup and args.real_dir is None and os.path.exists(args.temp_real_dir):
        print(f"\n[정리] 임시 폴더 삭제 중: {args.temp_real_dir}")
        shutil.rmtree(args.temp_real_dir)
        print("✅ 정리 완료")
    
    if fid_value is not None:
        # 결과를 파일로 저장
        result_file = os.path.join(args.generated_dir, "fid_score.txt")
        with open(result_file, 'w', encoding='utf-8') as f:
            f.write(f"FID Score: {fid_value:.2f}\n")
            f.write(f"Real images: {real_dir}\n")
            f.write(f"Generated images: {args.generated_dir}\n")
        print(f"\n✅ FID 점수가 저장되었습니다: {result_file}")
    
    print("="*60)


if __name__ == "__main__":
    main()

