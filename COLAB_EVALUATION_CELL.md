# Colab 평가 및 FID 측정 셀

## [셀 7] 평가 실행 + FID 계산

```python
# ========== [셀 7] 평가 실행 및 FID 계산 ==========
# 참고: facenet-pytorch, lpips, pytorch-fid는 이미 [셀 3]에서 설치되었습니다

import os

# 1. 평가 실행 (이미지 생성)
print("="*60)
print("[1/2] 평가 실행 중...")
print("="*60)

!python evaluate_v2.py \
    --checkpoint ./checkpoints_v2/split_fusion_best_best.pt \
    --csv_path ./data/validation_aligned_map.csv \
    --out_dir ./output/eval_results \
    --limit 100

# 2. FID 계산
print("\n" + "="*60)
print("[2/2] FID 계산 중...")
print("="*60)

!python calculate_fid.py \
    --generated_dir ./output/eval_results \
    --csv_path ./data/validation_aligned_map.csv \
    --cleanup

# 3. 결과 확인
print("\n" + "="*60)
print("결과 확인")
print("="*60)

# 평가 결과
result_file = './output/eval_results/evaluation_results.txt'
if os.path.exists(result_file):
    print("\n[평가 결과]")
    with open(result_file, 'r', encoding='utf-8') as f:
        print(f.read())
else:
    print("⚠️ 평가 결과 파일을 찾을 수 없습니다.")

# FID 점수
fid_file = './output/eval_results/fid_score.txt'
if os.path.exists(fid_file):
    print("\n[FID 점수]")
    with open(fid_file, 'r', encoding='utf-8') as f:
        print(f.read())
else:
    print("⚠️ FID 점수 파일을 찾을 수 없습니다.")
```

## 전체 평가 셀 (한 번에 실행)

```python
# ========== [셀 7] 평가 실행 및 FID 계산 (통합 버전) ==========
import os
import subprocess

def run_command(cmd, description):
    """명령어 실행 및 출력"""
    print("\n" + "="*60)
    print(f"{description}")
    print("="*60)
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("경고:", result.stderr)
    return result.returncode == 0

# 1. 평가 실행
success = run_command(
    "python evaluate_v2.py --checkpoint ./checkpoints_v2/split_fusion_best_best.pt --csv_path ./data/validation_aligned_map.csv --out_dir ./output/eval_results --limit 100",
    "[1/2] 평가 실행 중..."
)

if not success:
    print("❌ 평가 실행 실패")
else:
    # 2. FID 계산
    success = run_command(
        "python calculate_fid.py --generated_dir ./output/eval_results --csv_path ./data/validation_aligned_map.csv --cleanup",
        "[2/2] FID 계산 중..."
    )
    
    if not success:
        print("❌ FID 계산 실패")

# 3. 결과 확인
print("\n" + "="*60)
print("최종 결과")
print("="*60)

# 평가 결과
result_file = './output/eval_results/evaluation_results.txt'
if os.path.exists(result_file):
    print("\n📊 [평가 결과]")
    with open(result_file, 'r', encoding='utf-8') as f:
        print(f.read())
else:
    print("⚠️ 평가 결과 파일을 찾을 수 없습니다.")

# FID 점수
fid_file = './output/eval_results/fid_score.txt'
if os.path.exists(fid_file):
    print("\n📈 [FID 점수]")
    with open(fid_file, 'r', encoding='utf-8') as f:
        fid_content = f.read()
        print(fid_content)
        
        # FID 값 추출 및 해석
        try:
            fid_value = float(fid_content.split('FID Score:')[1].split('\n')[0].strip())
            print(f"\n💡 FID 점수 해석:")
            if fid_value < 50:
                print(f"   {fid_value:.2f} - 매우 좋은 품질 ✅")
            elif fid_value < 100:
                print(f"   {fid_value:.2f} - 좋은 품질")
            elif fid_value < 200:
                print(f"   {fid_value:.2f} - 보통 품질 ⚠️")
            else:
                print(f"   {fid_value:.2f} - 낮은 품질 ❌")
        except:
            pass
else:
    print("⚠️ FID 점수 파일을 찾을 수 없습니다.")
```

## 간단한 버전 (권장)

```python
# ========== [셀 7] 평가 실행 및 FID 계산 ==========
import os

# 1. 평가 실행
print("="*60)
print("[1/2] 평가 실행 중...")
print("="*60)
!python evaluate_v2.py --checkpoint ./checkpoints_v2/split_fusion_best_best.pt --csv_path ./data/validation_aligned_map.csv --out_dir ./output/eval_results --limit 100

# 2. FID 계산
print("\n" + "="*60)
print("[2/2] FID 계산 중...")
print("="*60)
!python calculate_fid.py --generated_dir ./output/eval_results --csv_path ./data/validation_aligned_map.csv --cleanup

# 3. 결과 확인
print("\n" + "="*60)
print("📊 최종 결과")
print("="*60)

# 평가 결과
if os.path.exists('./output/eval_results/evaluation_results.txt'):
    print("\n[평가 결과]")
    with open('./output/eval_results/evaluation_results.txt', 'r', encoding='utf-8') as f:
        print(f.read())

# FID 점수
if os.path.exists('./output/eval_results/fid_score.txt'):
    print("\n[FID 점수]")
    with open('./output/eval_results/fid_score.txt', 'r', encoding='utf-8') as f:
        print(f.read())
```

