# align_images.py
# 얼굴 정렬(Alignment) 스크립트 - FFHQ 스타일 정렬 (개선 버전)
# StyleGAN/e4e 모델 학습을 위한 필수 전처리 단계

import os
import sys
import dlib
import numpy as np
import PIL.Image
import scipy.ndimage
from tqdm import tqdm
import bz2
import urllib.request

# ==========================================
# 얼굴 랜드마크 모델 다운로드 (없으면 자동 다운로드)
# ==========================================
LANDMARKS_MODEL_URL = 'http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2'
LANDMARKS_MODEL_PATH = 'shape_predictor_68_face_landmarks.dat'

def unpack_bz2(src_path):
    dst_path = src_path[:-4]
    if os.path.exists(dst_path):
        return dst_path
    print(f'Decompressing {src_path}...')
    with bz2.BZ2File(src_path, 'rb') as f_in, open(dst_path, 'wb') as f_out:
        f_out.write(f_in.read())
    return dst_path

if not os.path.exists(LANDMARKS_MODEL_PATH):
    print(f'Downloading {LANDMARKS_MODEL_URL}...')
    urllib.request.urlretrieve(LANDMARKS_MODEL_URL, LANDMARKS_MODEL_PATH + '.bz2')
    unpack_bz2(LANDMARKS_MODEL_PATH + '.bz2')

# ==========================================
# 정렬 로직 (StyleGAN 공식 방식 - PIL.Image.QUAD 사용)
# ==========================================
def get_landmark(filepath, predictor, detector):
    """이미지에서 얼굴 랜드마크 추출"""
    img = dlib.load_rgb_image(filepath)
    dets = detector(img, 1)
    
    if len(dets) == 0:
        return None  # 얼굴 못 찾음
    
    # 가장 큰 얼굴 선택
    shape = predictor(img, dets[0])
    t = list(shape.parts())
    a = []
    for tt in t:
        a.append([tt.x, tt.y])
    lm = np.array(a)
    return lm

def align_face(filepath, predictor, detector, output_size=256, transform_size=1024, enable_padding=True):
    """FFHQ 스타일로 정렬 및 크롭 (PIL.Image.QUAD 사용)"""
    lm = get_landmark(filepath, predictor, detector)
    if lm is None:
        return None

    # FFHQ 표준 눈 위치 기준점
    lm_eye_left      = lm[36 : 42]  # left-clockwise
    lm_eye_right     = lm[42 : 48]  # right-clockwise
    lm_mouth_outer   = lm[48 : 60]  # left-clockwise

    # 눈 중심 계산
    eye_left     = np.mean(lm_eye_left, axis=0)
    eye_right    = np.mean(lm_eye_right, axis=0)
    eye_avg      = (eye_left + eye_right) * 0.5
    eye_to_eye   = eye_right - eye_left
    mouth_left   = lm_mouth_outer[0]
    mouth_right  = lm_mouth_outer[6]
    mouth_avg    = (mouth_left + mouth_right) * 0.5
    eye_to_mouth = mouth_avg - eye_avg

    # 기하학적 변환 (회전 및 스케일링)
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    qsize = np.hypot(*x) * 2

    # 이미지 변환 적용
    img = PIL.Image.open(filepath).convert('RGB')
    
    # QUAD 변환 (PIL.Image.QUAD 사용 - 더 정확한 변환)
    img = img.transform((transform_size, transform_size), PIL.Image.QUAD, (quad + 0.5).flatten(), PIL.Image.BILINEAR)
    if output_size < transform_size:
        img = img.resize((output_size, output_size), PIL.Image.LANCZOS)

    return img

# ==========================================
# 실행 부분 (수정됨: 개수 제한 기능 추가)
# ==========================================
def run_alignment(raw_dir, aligned_dir, output_size=256, limit=None):
    print(f"Aligning images from '{raw_dir}' to '{aligned_dir}'...")
    print(f"Output size: {output_size}x{output_size}")
    if limit is not None:
        print(f"🧪 테스트 모드: {limit}장만 처리합니다.")
    
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(LANDMARKS_MODEL_PATH)
    
    os.makedirs(aligned_dir, exist_ok=True)
    
    # 하위 폴더 구조 유지 (Family Dataset 특성 고려)
    success_count = 0
    fail_count = 0
    total_processed = 0  # 전체 처리 개수 카운트
    
    # os.walk로 모든 하위 폴더 탐색
    for root, dirs, files in os.walk(raw_dir):
        for file in files:
            # 테스트 모드: 제한 개수에 도달하면 종료
            if limit is not None and total_processed >= limit:
                print(f"\n[TEST STOP] 테스트 제한({limit}장)에 도달하여 멈춥니다.")
                print(f"✅ 완료! 성공: {success_count}, 실패: {fail_count}")
                print(f"📂 정렬된 데이터 위치: {aligned_dir}")
                return

            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                src_path = os.path.join(root, file)
                
                # 저장 경로 계산
                rel_path = os.path.relpath(src_path, raw_dir)
                dst_path = os.path.join(aligned_dir, rel_path)
                os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                
                try:
                    aligned_img = align_face(src_path, predictor, detector, output_size=output_size)
                    if aligned_img is not None:
                        aligned_img.save(dst_path)
                        success_count += 1
                        total_processed += 1  # 카운트 증가
                        print(f"[{total_processed}] [OK] {rel_path}")
                    else:
                        print(f"[{total_processed}] [FAIL] No face detected: {rel_path}")
                        fail_count += 1
                        total_processed += 1  # 실패해도 카운트는 증가
                except Exception as e:
                    print(f"[ERROR] {rel_path}: {e}")
                    fail_count += 1
                    total_processed += 1

    print(f"\n✅ 완료! 성공: {success_count}, 실패: {fail_count}")
    print(f"📂 정렬된 데이터 위치: {aligned_dir}")

# 사용 예시
if __name__ == "__main__":
    # 1. 경로 설정 (사용자 환경에 맞게)
    RAW_DATA_DIR = './data/FF-Database/validation/validation'      # 원본 폴더
    ALIGNED_DATA_DIR = './data/validation-aligned-2'     # 정렬된 이미지 저장 폴더
    OUTPUT_SIZE = 256  # 학습용 권장 크기: 256
    
    # 명령줄 인자 지원
    import argparse
    parser = argparse.ArgumentParser(description='얼굴 정렬 - FFHQ 스타일')
    parser.add_argument('--input_dir', type=str, default=RAW_DATA_DIR, help='원본 이미지 디렉토리')
    parser.add_argument('--output_dir', type=str, default=ALIGNED_DATA_DIR, help='정렬된 이미지 저장 디렉토리')
    parser.add_argument('--output_size', type=int, default=OUTPUT_SIZE, help='출력 이미지 크기 (기본: 256)')
    parser.add_argument('--limit', type=int, default=None, help='테스트 모드: 처리할 이미지 개수 제한 (기본: None=전체 실행, 테스트: --limit 10)')
    
    args = parser.parse_args()
    
    # 전체 실행 모드: limit=None (기본값)
    # 테스트 모드: --limit 10 (10장만 처리)
    run_alignment(args.input_dir, args.output_dir, args.output_size, limit=args.limit)

