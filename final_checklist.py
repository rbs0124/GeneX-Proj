# final_checklist.py
# 학습 시작 전 최종 체크리스트

import os

print("="*60)
print("학습 시작 전 최종 체크리스트")
print("="*60)

checks = []

# 1. 정렬된 이미지 폴더
aligned_exists = os.path.exists('./data/FF-Database-Aligned')
checks.append(("정렬된 이미지 폴더", aligned_exists, "./data/FF-Database-Aligned"))

# 2. CSV 파일
csv_exists = os.path.exists('./data/ff_database_map.csv')
checks.append(("CSV 매핑 파일", csv_exists, "./data/ff_database_map.csv"))

# 3. e4e 체크포인트
e4e_exists = os.path.exists('./pretrained_models/e4e_ffhq_encode.pt')
checks.append(("e4e 인코더 체크포인트", e4e_exists, "./pretrained_models/e4e_ffhq_encode.pt"))

# 4. StyleGAN 체크포인트
stylegan_exists = os.path.exists('./pretrained_models/ffhq.pkl')
checks.append(("StyleGAN 생성기 체크포인트", stylegan_exists, "./pretrained_models/ffhq.pkl"))

# 5. my_models.py 확인
models_exists = os.path.exists('./my_models.py')
checks.append(("my_models.py", models_exists, "./my_models.py"))

# 결과 출력
all_ok = True
for name, exists, path in checks:
    status = "OK" if exists else "MISSING"
    icon = "✓" if exists else "✗"
    print(f"{icon} {name}: {status} - {path}")
    if not exists:
        all_ok = False

print("="*60)

if all_ok:
    print("✅ 모든 필수 파일이 준비되었습니다!")
    print("\n📋 학습 설정 확인:")
    print("   - QUICK_TEST_MODE: True (빠른 테스트 모드)")
    print("   - QUICK_TEST_MAX_SAMPLES: 1000")
    print("   - QUICK_TEST_EPOCHS: 10")
    print("\n🚀 학습 시작 명령어:")
    print("   python train.py")
    print("\n💡 참고:")
    print("   - 학습 시작 후 generated_samples/ 폴더에서 결과 확인")
    print("   - 로그는 logs/ 폴더에 저장됩니다")
    print("   - 체크포인트는 checkpoints/ 폴더에 저장됩니다")
else:
    print("❌ 일부 필수 파일이 없습니다. 위 목록을 확인하세요.")

print("="*60)

