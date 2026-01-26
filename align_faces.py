# align_faces.py
# 얼굴 정렬(Alignment) 스크립트 - FFHQ 스타일 정렬
# StyleGAN/e4e 모델 학습을 위한 필수 전처리 단계

import os
import sys
import argparse
import dlib
import numpy as np
import scipy.ndimage
import cv2
from tqdm import tqdm
import wget
from pathlib import Path
import logging
from typing import Optional, Tuple, List
from multiprocessing import Pool, cpu_count, Manager
from functools import partial
import time

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('align_faces.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def download_landmark_model(model_path: str = 'shape_predictor_68_face_landmarks.dat') -> str:
    """얼굴 랜드마크 모델 다운로드"""
    if os.path.exists(model_path):
        logger.info(f"✅ 랜드마크 모델이 이미 존재합니다: {model_path}")
        return model_path
    
    logger.info("⬇️ 얼굴 인식 모델을 다운로드합니다...")
    url = 'https://github.com/italojs/facial-landmarks-recognition/raw/master/shape_predictor_68_face_landmarks.dat'
    
    try:
        wget.download(url, model_path)
        logger.info(f"\n✅ 다운로드 완료: {model_path}")
        return model_path
    except Exception as e:
        logger.error(f"❌ 다운로드 실패: {e}")
        logger.error("수동으로 다운로드하세요:")
        logger.error(f"  {url}")
        logger.error(f"  저장 위치: {model_path}")
        sys.exit(1)


def get_landmark(filepath: str, predictor) -> Optional[np.ndarray]:
    """이미지에서 얼굴 랜드마크 추출"""
    try:
        detector = dlib.get_frontal_face_detector()
        img = dlib.load_rgb_image(filepath)
        dets = detector(img, 1)
        
        if len(dets) == 0:
            return None  # 얼굴 못 찾음
        
        shape = predictor(img, dets[0])
        t = list(shape.parts())
        landmarks = []
        for point in t:
            landmarks.append([point.x, point.y])
        lm = np.array(landmarks)
        return lm
    except Exception as e:
        logger.warning(f"랜드마크 추출 실패 ({filepath}): {e}")
        return None


def align_face(
    filepath: str,
    predictor,
    output_size: int = 1024,
    transform_size: int = 4096,
    enable_padding: bool = True
) -> Optional[np.ndarray]:
    """
    FFHQ 스타일 얼굴 정렬
    
    Args:
        filepath: 입력 이미지 경로
        predictor: dlib shape predictor
        output_size: 최종 출력 이미지 크기
        transform_size: 변환 중간 단계 이미지 크기
        enable_padding: 패딩 사용 여부
    
    Returns:
        정렬된 이미지 (numpy array) 또는 None
    """
    lm = get_landmark(filepath, predictor)
    if lm is None:
        return None

    try:
        # FFHQ 표준 눈 위치 계산
        lm_eye_left = lm[36:42]  # left eye landmarks
        lm_eye_right = lm[42:48]  # right eye landmarks
        lm_mouth_outer = lm[48:60]  # mouth landmarks
        
        eye_left = np.mean(lm_eye_left, axis=0)
        eye_right = np.mean(lm_eye_right, axis=0)
        mouth_avg = np.mean(lm_mouth_outer, axis=0)
        
        eye_to_eye = eye_right - eye_left
        eye_to_mouth = mouth_avg - ((eye_left + eye_right) / 2)
        
        # 정렬을 위한 변환 행렬 계산
        x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
        x /= np.hypot(*x)
        x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
        y = np.flipud(x) * [-1, 1]
        c = eye_left + eye_right + x * 0.1
        quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
        qsize = np.hypot(*x) * 2

        # 이미지 로드
        img = dlib.load_rgb_image(filepath)
        
        # Crop
        border = max(int(np.rint(qsize * 0.1)), 3)
        crop = (
            int(np.floor(min(quad[:, 0]))),
            int(np.floor(min(quad[:, 1]))),
            int(np.ceil(max(quad[:, 0]))),
            int(np.ceil(max(quad[:, 1])))
        )
        crop = (
            max(crop[0] - border, 0),
            max(crop[1] - border, 0),
            min(crop[2] + border, img.shape[1]),
            min(crop[3] + border, img.shape[0])
        )
        
        if crop[2] - crop[0] < img.shape[1] or crop[3] - crop[1] < img.shape[0]:
            img = img[crop[1]:crop[3], crop[0]:crop[2]]
            quad -= crop[0:2]

        # Pad
        pad = (
            int(np.floor(min(quad[:, 0]))),
            int(np.floor(min(quad[:, 1]))),
            int(np.ceil(max(quad[:, 0]))),
            int(np.ceil(max(quad[:, 1])))
        )
        pad = (
            max(-pad[0] + border, 0),
            max(-pad[1] + border, 0),
            max(pad[2] - img.shape[1] + border, 0),
            max(pad[3] - img.shape[0] + border, 0)
        )
        
        if enable_padding and max(pad) > border - 4:
            pad = np.maximum(pad, int(np.rint(qsize * 0.3)))
            img = np.pad(
                np.float32(img),
                ((pad[1], pad[3]), (pad[0], pad[2]), (0, 0)),
                'reflect'
            )
            h, w, _ = img.shape
            y, x, _ = np.mgrid[:h, :w, :1]
            mask = 1.0 - np.minimum(
                np.minimum(np.float32(x) / pad[0], np.float32(w - 1 - x) / pad[2]),
                np.minimum(np.float32(y) / pad[1], np.float32(h - 1 - y) / pad[3])
            )
            mask = np.maximum(mask, 0.0)
            mask = np.minimum(mask, 1.0)
            blur = scipy.ndimage.gaussian_filter(
                img, [3.0 * w / qsize, 3.0 * w / qsize, 0]
            )
            img += (blur - img) * np.clip(mask * 3.0 + 1.0, 0.0, 1.0)
            img = np.uint8(np.clip(np.rint(img), 0, 255))
            quad += pad[0:2]

        # Transform (회전 및 크기 조절)
        img = cv2.resize(img, (transform_size, transform_size), interpolation=cv2.INTER_CUBIC)
        
        # Affine 변환 행렬 계산
        src_points = np.float32(quad) * (transform_size / qsize)
        dst_points = np.float32([
            [0, 0],
            [0, transform_size],
            [transform_size, transform_size],
            [transform_size, 0]
        ])
        
        # 3개 점만 사용하여 Affine 변환 행렬 계산
        M = cv2.getAffineTransform(src_points[:3], dst_points[:3])
        img = cv2.warpAffine(
            img, M, (transform_size, transform_size),
            flags=cv2.INTER_CUBIC
        )
        
        # 최종 크기로 리사이즈
        img = cv2.resize(img, (output_size, output_size), interpolation=cv2.INTER_AREA)
        
        return img
    except Exception as e:
        logger.warning(f"정렬 실패 ({filepath}): {e}")
        return None


def process_single_image(
    args_tuple: Tuple[Path, Path, Path, str, int, int, bool, bool]
) -> Tuple[str, bool, Optional[str]]:
    """
    단일 이미지 처리 함수 (병렬 처리용)
    
    Returns:
        (상대 경로, 성공 여부, 에러 메시지)
    """
    img_file, input_path, output_path, model_path, output_size, transform_size, enable_padding, skip_existing = args_tuple
    
    try:
        # 상대 경로 계산
        relative_path = img_file.relative_to(input_path)
        output_file = output_path / relative_path
        
        # 기존 파일 스킵
        if skip_existing and output_file.exists():
            return (str(relative_path), True, "skipped")
        
        # 출력 디렉토리 생성
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # 워커 프로세스에서 모델 로드 (각 프로세스마다 독립적으로)
        predictor = dlib.shape_predictor(model_path)
        
        # 얼굴 정렬
        aligned_img = align_face(
            str(img_file),
            predictor,
            output_size=output_size,
            transform_size=transform_size,
            enable_padding=enable_padding
        )
        
        if aligned_img is not None:
            # OpenCV는 BGR을 사용하므로 RGB로 변환 후 저장
            aligned_img_bgr = cv2.cvtColor(aligned_img, cv2.COLOR_RGB2BGR)
            
            # 원본 파일 확장자 유지
            output_file_str = str(output_file)
            if img_file.suffix.lower() in ['.jpg', '.jpeg']:
                cv2.imwrite(output_file_str, aligned_img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                cv2.imwrite(output_file_str, aligned_img_bgr)
            
            return (str(relative_path), True, None)
        else:
            return (str(relative_path), False, "얼굴을 찾을 수 없음")
    except Exception as e:
        try:
            rel_path = str(img_file.relative_to(input_path))
        except ValueError:
            rel_path = img_file.name
        return (rel_path, False, str(e))


def process_images(
    input_dir: str,
    output_dir: str,
    model_path: str,
    output_size: int = 1024,
    transform_size: int = 4096,
    enable_padding: bool = True,
    skip_existing: bool = True,
    num_workers: Optional[int] = None,
    image_extensions: Tuple[str, ...] = ('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG')
) -> Tuple[int, int, int]:
    """
    이미지 배치 처리 (하위 디렉토리 구조 유지, 병렬 처리)
    
    Args:
        num_workers: 병렬 처리 워커 수 (None이면 CPU 코어 수 - 1)
    
    Returns:
        (성공 개수, 실패 개수, 스킵 개수)
    """
    input_path = Path(input_dir).resolve()
    output_path = Path(output_dir).resolve()
    
    if not input_path.exists():
        logger.error(f"❌ 입력 디렉토리가 존재하지 않습니다: {input_dir}")
        sys.exit(1)
    
    # 출력 디렉토리 생성
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 재귀적으로 모든 이미지 파일 찾기 (하위 디렉토리 포함)
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_path.rglob(f'*{ext}'))
    
    if len(image_files) == 0:
        logger.error(f"❌ 이미지 파일을 찾을 수 없습니다: {input_dir}")
        sys.exit(1)
    
    # 워커 수 설정
    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)  # CPU 코어 수 - 1 (시스템 안정성)
    
    logger.info(f"🚀 총 {len(image_files)}장의 이미지를 정렬(Alignment) 합니다...")
    logger.info(f"📂 입력: {input_dir}")
    logger.info(f"📂 출력: {output_dir}")
    logger.info(f"⚙️  설정: output_size={output_size}, transform_size={transform_size}")
    logger.info(f"📁 하위 디렉토리 구조를 그대로 유지합니다.")
    logger.info(f"⚡ 병렬 처리: {num_workers}개 워커 사용 (CPU 코어: {cpu_count()}개)")
    
    # 예상 시간 계산 (i9-10900K 기준 추정)
    # 일반적인 처리 속도: 9 워커 기준 약 0.3~0.8초/이미지 (이미지 크기와 복잡도에 따라)
    estimated_avg_time = 0.5  # 보수적 추정 (초/이미지)
    estimated_total_time = len(image_files) * estimated_avg_time / num_workers
    logger.info(f"⏱️  예상 처리 시간: 약 {estimated_total_time/60:.1f}분 ({estimated_total_time:.0f}초)")
    logger.info(f"💡 실제 시간은 이미지 크기와 복잡도에 따라 달라질 수 있습니다.")
    
    # 처리할 이미지 목록 준비 (스킵할 파일 제외)
    tasks = []
    skip_count = 0
    
    for img_file in image_files:
        try:
            relative_path = img_file.relative_to(input_path)
        except ValueError:
            continue
        
        output_file = output_path / relative_path
        
        # 기존 파일 스킵
        if skip_existing and output_file.exists():
            skip_count += 1
            continue
        
        tasks.append((
            img_file, input_path, output_path, model_path,
            output_size, transform_size, enable_padding, skip_existing
        ))
    
    if len(tasks) == 0:
        logger.info(f"⏭️  처리할 이미지가 없습니다. (모두 스킵됨: {skip_count}개)")
        return 0, 0, skip_count
    
    # 병렬 처리
    success_count = 0
    fail_count = 0
    
    start_time = time.time()
    
    with Pool(processes=num_workers) as pool:
        # 진행 상황 표시와 함께 병렬 처리
        results = []
        with tqdm(total=len(tasks), desc="정렬 중", unit="이미지") as pbar:
            for result in pool.imap(process_single_image, tasks):
                results.append(result)
                relative_path, success, error_msg = result
                
                if success:
                    if error_msg == "skipped":
                        skip_count += 1
                    else:
                        success_count += 1
                else:
                    fail_count += 1
                    if error_msg:
                        logger.debug(f"⚠️ {relative_path}: {error_msg}")
                
                pbar.update(1)
    
    elapsed_time = time.time() - start_time
    
    # 성능 통계
    if success_count > 0:
        total_processed = success_count + fail_count
        avg_time = elapsed_time / total_processed
        images_per_sec = total_processed / elapsed_time
        images_per_hour = images_per_sec * 3600
        
        logger.info(f"\n⏱️  처리 시간: {elapsed_time:.1f}초 ({elapsed_time/60:.1f}분)")
        logger.info(f"⚡ 평균 처리 속도: {avg_time:.2f}초/이미지")
        logger.info(f"⚡ 처리량: {images_per_sec:.2f} 이미지/초 ({images_per_hour:.0f} 이미지/시간)")
        
        # 남은 이미지 예상 시간 계산 (스킵 제외)
        if skip_count > 0:
            logger.info(f"💡 {skip_count}개 이미지는 이미 처리되어 스킵되었습니다.")
    
    return success_count, fail_count, skip_count


def main():
    parser = argparse.ArgumentParser(
        description="얼굴 정렬(Alignment) - FFHQ 스타일",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  # 기본 사용 (하위 디렉토리 구조 유지)
  python align_faces.py --input_dir data/FF-Database/train --output_dir data/aligned
  
  # 256x256 크기로 정렬 (학습용)
  python align_faces.py --input_dir data/FF-Database/train --output_dir data/aligned --output_size 256
  
  # 기존 파일 덮어쓰기
  python align_faces.py --input_dir data/FF-Database/train --output_dir data/aligned --no_skip_existing
  
  # 병렬 처리 워커 수 지정 (기본: CPU 코어 수 - 1)
  python align_faces.py --input_dir data/FF-Database/train --output_dir data/aligned --num_workers 8
  
  # 주의: 입력 디렉토리의 하위 디렉토리 구조가 그대로 출력 디렉토리에 복사됩니다.
  # 예: data/FF-Database/train/train/img1.jpg -> data/aligned/train/img1.jpg
        """
    )
    
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='원본 이미지가 있는 디렉토리 경로'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='정렬된 이미지가 저장될 디렉토리 경로'
    )
    parser.add_argument(
        '--output_size',
        type=int,
        default=1024,
        help='최종 출력 이미지 크기 (기본: 1024, 학습용 권장: 256)'
    )
    parser.add_argument(
        '--transform_size',
        type=int,
        default=4096,
        help='변환 중간 단계 이미지 크기 (기본: 4096)'
    )
    parser.add_argument(
        '--disable_padding',
        action='store_true',
        help='패딩 비활성화 (더 빠르지만 품질 저하 가능)'
    )
    parser.add_argument(
        '--no_skip_existing',
        action='store_true',
        help='기존 파일 덮어쓰기 (기본: 기존 파일 스킵)'
    )
    parser.add_argument(
        '--model_path',
        type=str,
        default='shape_predictor_68_face_landmarks.dat',
        help='랜드마크 모델 파일 경로 (기본: shape_predictor_68_face_landmarks.dat)'
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=None,
        help=f'병렬 처리 워커 수 (기본: CPU 코어 수 - 1, 현재: {max(1, cpu_count() - 1)}). '
             f'i9-10900K 권장: 9 (기본값) 또는 10 (최대 성능)'
    )
    
    args = parser.parse_args()
    
    # 랜드마크 모델 다운로드
    model_path = download_landmark_model(args.model_path)
    logger.info("✅ 랜드마크 모델 준비 완료")
    
    # 워커 수 설정
    # i9-10900K (10코어 20스레드): 기본값 9 워커 권장
    # 하이퍼스레딩을 고려하면 더 많은 워커 가능하지만, 이미지 처리에는 물리 코어 수가 중요
    cpu_cores = cpu_count()
    if args.num_workers is None:
        num_workers = max(1, cpu_cores - 1)
        logger.info(f"💡 CPU 정보: {cpu_cores}개 코어 감지 → {num_workers}개 워커 사용 (권장)")
        if cpu_cores >= 10:
            logger.info(f"💡 i9-10900K 감지: 최대 성능을 원하면 --num_workers 10 사용 가능")
    else:
        num_workers = max(1, min(args.num_workers, cpu_cores))
        logger.info(f"💡 사용자 지정: {num_workers}개 워커 사용")
    
    # 이미지 처리 (병렬 처리)
    success, fail, skip = process_images(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model_path=model_path,
        output_size=args.output_size,
        transform_size=args.transform_size,
        enable_padding=not args.disable_padding,
        skip_existing=not args.no_skip_existing,
        num_workers=num_workers
    )
    
    # 결과 요약
    total = success + fail + skip
    logger.info("\n" + "="*60)
    logger.info("✅ 정렬 완료!")
    logger.info("="*60)
    logger.info(f"📊 성공: {success}/{total} ({success/total*100:.1f}%)")
    logger.info(f"❌ 실패: {fail}/{total} ({fail/total*100:.1f}%)")
    if skip > 0:
        logger.info(f"⏭️  스킵: {skip}/{total} ({skip/total*100:.1f}%)")
    logger.info(f"📂 정렬된 데이터 위치: {args.output_dir}")
    logger.info(f"📁 원본 파일 구조가 그대로 유지되었습니다.")
    logger.info("\n💡 다음 단계:")
    logger.info("   1. 정렬된 이미지 품질 확인")
    logger.info("   2. train.py에서 데이터 경로를 aligned 폴더로 변경")
    logger.info("   3. 학습 시작!")


if __name__ == '__main__':
    main()

