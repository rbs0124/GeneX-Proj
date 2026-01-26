# Validation 이미지 정렬 가이드

## 1. dlib 설치 (필수)

### Windows에서 dlib 설치 방법

**방법 1: 미리 컴파일된 wheel 사용 (권장)**
```bash
# Python 3.10/3.11/3.12용 미리 컴파일된 wheel 다운로드
# https://github.com/z-mahmud22/DLIB_Windows_Python3.x/releases
# 또는
pip install dlib-binary
```

**방법 2: conda 사용 (가장 쉬움)**
```bash
conda install -c conda-forge dlib
```

**방법 3: CMake 설치 후 빌드**
1. CMake 다운로드: https://cmake.org/download/
2. 설치 시 "Add CMake to system PATH" 체크
3. Visual Studio Build Tools 설치
4. `pip install dlib`

## 2. Validation 이미지 정렬 실행

### 기본 실행 (256x256 크기, 학습용)
```bash
python align_faces.py \
    --input_dir "./data/FF-Database/validation/validation" \
    --output_dir "./data/validation-aligned" \
    --output_size 256 \
    --num_workers 4
```

### 고해상도 정렬 (1024x1024, 평가용)
```bash
python align_faces.py \
    --input_dir "./data/FF-Database/validation/validation" \
    --output_dir "./data/validation-aligned" \
    --output_size 1024 \
    --num_workers 4
```

### 옵션 설명
- `--input_dir`: 원본 validation 이미지 폴더
- `--output_dir`: 정렬된 이미지 저장 폴더
- `--output_size`: 출력 이미지 크기 (256 또는 1024)
- `--num_workers`: 병렬 처리 워커 수 (CPU 코어 수에 맞게 조정)

## 3. 정렬 완료 후 CSV 파일 업데이트

정렬이 완료되면 새로운 CSV 파일을 생성합니다:

```bash
python create_validation_csv.py \
    --validation_path "./data/validation-aligned" \
    --output_path "./data/validation_aligned_map.csv"
```

또는 `update_csv_for_aligned.py`를 사용:

```bash
python update_csv_for_aligned.py \
    --aligned_path "./data/validation-aligned" \
    --output_path "./data/validation_aligned_map.csv"
```

## 4. 예상 처리 시간

- 총 이미지: 약 708장
- 워커 4개 기준: 약 3-5분
- 워커 8개 기준: 약 2-3분

## 5. 주의사항

- 정렬 실패한 이미지는 건너뜁니다
- 하위 폴더 구조가 그대로 유지됩니다
- 기존 파일은 자동으로 스킵됩니다 (덮어쓰려면 `--no_skip_existing` 사용)

