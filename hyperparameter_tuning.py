"""
가중치 하이퍼파라미터 자동 튜닝 스크립트

여러 가중치 조합을 자동으로 시도하고 평가하여 최적 조합을 찾습니다.
"""

import os
import sys
import json
import subprocess
import shutil
from datetime import datetime
from pathlib import Path
import argparse
import re

# 경로 설정
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)


class WeightConfig:
    """가중치 조합 정의"""
    def __init__(self, name, w_latent, w_lpips, w_identity, 
                 identity_start_epoch=10, identity_max_epoch=25):
        self.name = name
        self.w_latent = w_latent
        self.w_lpips = w_lpips
        self.w_identity = w_identity
        self.identity_start_epoch = identity_start_epoch
        self.identity_max_epoch = identity_max_epoch
    
    def __repr__(self):
        return f"{self.name}: W_LATENT={self.w_latent}, W_LPIPS={self.w_lpips}, W_IDENTITY={self.w_identity}"


def define_weight_configs(fast_test=False, medium_test=False):
    """테스트할 가중치 조합들을 정의"""
    if fast_test:
        # 빠른 테스트용: 3개 조합만
        configs = [
            WeightConfig("baseline", w_latent=3.0, w_lpips=1.0, w_identity=0.1),
            WeightConfig("latent_heavy", w_latent=5.0, w_lpips=0.5, w_identity=0.1),
            WeightConfig("identity_heavy", w_latent=3.0, w_lpips=1.0, w_identity=0.3),
        ]
    elif medium_test:
        # 중간 모드: 5개 핵심 조합만 (추천)
        configs = [
            WeightConfig("baseline", w_latent=3.0, w_lpips=1.0, w_identity=0.1),
            WeightConfig("latent_heavy", w_latent=5.0, w_lpips=0.5, w_identity=0.1),
            WeightConfig("lpips_heavy", w_latent=2.0, w_lpips=2.0, w_identity=0.1),
            WeightConfig("identity_heavy", w_latent=3.0, w_lpips=1.0, w_identity=0.3),
            WeightConfig("balanced_1", w_latent=2.5, w_lpips=1.5, w_identity=0.15),
        ]
    else:
        # 전체 조합
        configs = [
            # 기본 조합 (현재 설정)
            WeightConfig("baseline", w_latent=3.0, w_lpips=1.0, w_identity=0.1),
            
            # Latent Loss 강조 (얼굴 구조 학습 우선)
            WeightConfig("latent_heavy", w_latent=5.0, w_lpips=0.5, w_identity=0.1),
            WeightConfig("latent_very_heavy", w_latent=7.0, w_lpips=0.3, w_identity=0.05),
            
            # LPIPS Loss 강조 (지각 품질 우선)
            WeightConfig("lpips_heavy", w_latent=2.0, w_lpips=2.0, w_identity=0.1),
            
            # Identity Loss 강조 (유사도 우선)
            WeightConfig("identity_heavy", w_latent=3.0, w_lpips=1.0, w_identity=0.3),
            WeightConfig("identity_very_heavy", w_latent=2.0, w_lpips=0.5, w_identity=0.5),
            
            # 균형 조합
            WeightConfig("balanced_1", w_latent=2.5, w_lpips=1.5, w_identity=0.15),
            WeightConfig("balanced_2", w_latent=4.0, w_lpips=1.0, w_identity=0.2),
            
            # Identity Loss 시작 시점 조정
            WeightConfig("identity_early", w_latent=3.0, w_lpips=1.0, w_identity=0.1,
                         identity_start_epoch=5, identity_max_epoch=15),
            WeightConfig("identity_late", w_latent=3.0, w_lpips=1.0, w_identity=0.1,
                         identity_start_epoch=15, identity_max_epoch=30),
        ]
    return configs


def modify_train_config_safe(config_name, weight_config, train_file='train.py', 
                             quick_test_samples=1000, quick_test_epochs=10):
    """train.py의 Config 클래스를 안전하게 수정 (단순 문자열 치환)"""
    train_path = os.path.join(PROJECT_ROOT, train_file)
    
    # 백업 생성
    backup_path = train_path + '.backup'
    if not os.path.exists(backup_path):
        shutil.copy2(train_path, backup_path)
        print(f"원본 train.py 백업: {backup_path}")
    
    # 파일 읽기
    with open(train_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    modified = False
    
    # 각 라인을 확인하고 수정
    for i, line in enumerate(lines):
        stripped = line.strip()
        
        # W_LATENT 수정
        if stripped.startswith('W_LATENT = ') and not stripped.startswith('#'):
            old_value = line.split('=')[1].split('#')[0].strip()
            lines[i] = line.replace(f'W_LATENT = {old_value}', f'W_LATENT = {weight_config.w_latent}')
            modified = True
        
        # W_LPIPS 수정
        elif stripped.startswith('W_LPIPS = ') and not stripped.startswith('#'):
            old_value = line.split('=')[1].split('#')[0].strip()
            lines[i] = line.replace(f'W_LPIPS = {old_value}', f'W_LPIPS = {weight_config.w_lpips}')
            modified = True
        
        # W_IDENTITY 수정
        elif stripped.startswith('W_IDENTITY = ') and not stripped.startswith('#'):
            old_value = line.split('=')[1].split('#')[0].strip()
            lines[i] = line.replace(f'W_IDENTITY = {old_value}', f'W_IDENTITY = {weight_config.w_identity}')
            modified = True
        
        # IDENTITY_START_EPOCH 수정
        elif stripped.startswith('IDENTITY_START_EPOCH = ') and not stripped.startswith('#'):
            old_value = line.split('=')[1].split('#')[0].strip()
            lines[i] = line.replace(f'IDENTITY_START_EPOCH = {old_value}', 
                                   f'IDENTITY_START_EPOCH = {weight_config.identity_start_epoch}')
            modified = True
        
        # IDENTITY_MAX_EPOCH 수정
        elif stripped.startswith('IDENTITY_MAX_EPOCH = ') and not stripped.startswith('#'):
            old_value = line.split('=')[1].split('#')[0].strip()
            lines[i] = line.replace(f'IDENTITY_MAX_EPOCH = {old_value}', 
                                   f'IDENTITY_MAX_EPOCH = {weight_config.identity_max_epoch}')
            modified = True
        
        # QUICK_TEST_MAX_SAMPLES 수정 (None이면 수정하지 않음 - 전체 데이터셋 사용)
        elif stripped.startswith('QUICK_TEST_MAX_SAMPLES = ') and not stripped.startswith('#') and quick_test_samples is not None:
            old_value = line.split('=')[1].split('#')[0].strip()
            lines[i] = line.replace(f'QUICK_TEST_MAX_SAMPLES = {old_value}', 
                                   f'QUICK_TEST_MAX_SAMPLES = {quick_test_samples}')
            modified = True
        
        # QUICK_TEST_MODE 수정 (본격 학습 모드일 때 False로 설정)
        elif stripped.startswith('QUICK_TEST_MODE = ') and not stripped.startswith('#'):
            if quick_test_samples is None:
                # 본격 학습 모드: QUICK_TEST_MODE = False
                lines[i] = line.replace('QUICK_TEST_MODE = True', 'QUICK_TEST_MODE = False')
                modified = True
            else:
                # 빠른 테스트 모드: QUICK_TEST_MODE = True
                lines[i] = line.replace('QUICK_TEST_MODE = False', 'QUICK_TEST_MODE = True')
                modified = True
        
        # QUICK_TEST_EPOCHS 수정
        elif stripped.startswith('QUICK_TEST_EPOCHS = ') and not stripped.startswith('#'):
            old_value = line.split('=')[1].split('#')[0].strip()
            lines[i] = line.replace(f'QUICK_TEST_EPOCHS = {old_value}', 
                                   f'QUICK_TEST_EPOCHS = {quick_test_epochs}')
            modified = True
    
    if modified:
        # 파일 저장
        with open(train_path, 'w', encoding='utf-8', newline='') as f:
            f.writelines(lines)
        if quick_test_samples is None:
            print(f"train.py 설정 수정 완료: {weight_config.name} (전체 데이터셋, Epoch: {quick_test_epochs})")
        else:
            print(f"train.py 설정 수정 완료: {weight_config.name} (샘플: {quick_test_samples}, Epoch: {quick_test_epochs})")
    else:
        print(f"설정 수정 실패: train.py에서 해당 라인을 찾을 수 없습니다")


def restore_train_config(train_file='train.py'):
    """train.py를 원본으로 복원"""
    train_path = os.path.join(PROJECT_ROOT, train_file)
    backup_path = train_path + '.backup'
    
    if os.path.exists(backup_path):
        shutil.copy2(backup_path, train_path)
        print(f"train.py 원본 복원 완료")
    else:
        print(f"백업 파일이 없습니다: {backup_path}")


def run_training(config_name, quick_test=True, epochs=10):
    """학습 실행"""
    print(f"\n{'='*60}")
    print(f"학습 시작: {config_name}")
    print(f"{'='*60}")
    
    cmd = [sys.executable, 'train.py']
    
    # 빠른 테스트 모드 확인 (train.py에서 QUICK_TEST_MODE 확인 필요)
    if quick_test:
        print("[FAST] 빠른 테스트 모드로 실행")
    
    try:
        result = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=False,  # 실시간 출력 보기
            text=True
        )
        print(f"[OK] 학습 완료: {config_name}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[FAIL] 학습 실패: {config_name}")
        print(f"오류: {e}")
        return False


def run_evaluation(config_name, checkpoint_path=None, max_samples=100):
    """평가 실행"""
    print(f"\n{'='*60}")
    print(f"평가 시작: {config_name}")
    print(f"{'='*60}")
    
    # 체크포인트 경로 결정: 지정된 경로가 없으면 기본 경로 사용
    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        # 먼저 조합별 체크포인트 확인
        combo_checkpoint = f'./checkpoints/best_mlp_phase1_{config_name}.pt'
        if os.path.exists(combo_checkpoint):
            checkpoint_path = combo_checkpoint
        else:
            checkpoint_path = './checkpoints/best_mlp_phase1.pt'
    
    output_json = f'./logs/eval_{config_name}.json'
    
    cmd = [
        sys.executable, 'evaluation.py',
        '--checkpoint', checkpoint_path,
        '--output_json', output_json,
        '--max_samples', str(max_samples)  # 빠른 평가를 위해 샘플 수 제한
    ]
    
    try:
        result = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True
        )
        print(f"[OK] 평가 완료: {config_name}")
        return output_json
    except subprocess.CalledProcessError as e:
        print(f"[FAIL] 평가 실패: {config_name}")
        print(f"오류: {e.stderr if e.stderr else e}")
        return None


def load_evaluation_results(json_path):
    """평가 결과 로드"""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"[WARN]  결과 로드 실패: {json_path}, 오류: {e}")
        return None


def compare_results(all_results):
    """모든 결과를 비교하고 최적 조합 찾기"""
    print(f"\n{'='*60}")
    print("결과 비교 및 분석")
    print(f"{'='*60}\n")
    
    # 결과 정리
    comparison = []
    
    for config_name, result in all_results.items():
        if result is None:
            continue
        
        metrics = result.get('arcface_similarity', {})
        fid = result.get('fid_score', float('inf'))
        
        # 주요 지표 추출
        pred_vs_real = metrics.get('pred_vs_real', 0.0)
        pred_vs_father = metrics.get('pred_vs_father', 0.0)
        pred_vs_mother = metrics.get('pred_vs_mother', 0.0)
        
        comparison.append({
            'config': config_name,
            'pred_vs_real': pred_vs_real,
            'pred_vs_father': pred_vs_father,
            'pred_vs_mother': pred_vs_mother,
            'fid_score': fid,
            'composite_score': pred_vs_real * 0.7 - (fid / 100) * 0.3  # 종합 점수 (높을수록 좋음)
        })
    
    # 정렬 (pred_vs_real 기준)
    comparison.sort(key=lambda x: x['pred_vs_real'], reverse=True)
    
    # 결과 출력
    print("=" * 80)
    print(f"{'조합':<20} {'Pred vs Real':<15} {'FID':<12} {'종합점수':<12}")
    print("=" * 80)
    
    for item in comparison:
        print(f"{item['config']:<20} {item['pred_vs_real']:<15.4f} "
              f"{item['fid_score']:<12.2f} {item['composite_score']:<12.4f}")
    
    print("=" * 80)
    
    # 최적 조합 출력
    if comparison:
        best = comparison[0]
        print(f"\n[BEST] 최적 조합: {best['config']}")
        print(f"   - Pred vs Real: {best['pred_vs_real']:.4f}")
        print(f"   - FID Score: {best['fid_score']:.2f}")
        print(f"   - 종합 점수: {best['composite_score']:.4f}")
    
    return comparison


def save_comparison_report(comparison, weight_configs, output_path='./logs/hyperparameter_tuning_report.json'):
    """비교 결과를 JSON으로 저장"""
    report = {
        'timestamp': datetime.now().isoformat(),
        'configs': {cfg.name: {
            'w_latent': cfg.w_latent,
            'w_lpips': cfg.w_lpips,
            'w_identity': cfg.w_identity,
            'identity_start_epoch': cfg.identity_start_epoch,
            'identity_max_epoch': cfg.identity_max_epoch
        } for cfg in weight_configs},
        'results': comparison
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n[OK] 비교 리포트 저장: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='가중치 하이퍼파라미터 자동 튜닝')
    parser.add_argument('--skip_training', action='store_true',
                       help='학습을 건너뛰고 기존 체크포인트만 평가 (체크포인트가 이미 있는 경우)')
    parser.add_argument('--configs', type=str, nargs='+', default=None,
                       help='특정 조합만 테스트 (예: baseline latent_heavy)')
    parser.add_argument('--quick_test', action='store_true', default=False,
                       help='빠른 테스트 모드 사용 (기본값: False, 본격 학습 모드)')
    parser.add_argument('--epochs', type=int, default=None,
                       help='학습 epoch 수 (기본값: 본격 학습 모드에서는 50)')
    parser.add_argument('--samples', type=int, default=None,
                       help='학습 샘플 수 (기본값: 본격 학습 모드에서는 전체 데이터셋)')
    parser.add_argument('--eval_samples', type=int, default=None,
                       help='평가 샘플 수 (기본값: 본격 학습 모드에서는 500)')
    parser.add_argument('--fast', action='store_true',
                       help='초고속 테스트 모드: 3개 조합만, 200 샘플, 3 epoch, 100 평가 샘플')
    parser.add_argument('--medium', action='store_true',
                       help='중간 모드: 5개 핵심 조합만 테스트 (추천)')
    
    args = parser.parse_args()
    
    # 본격 학습 모드 기본값 설정
    if args.fast:
        # 빠른 테스트 모드
        fast_test_mode = True
        medium_test_mode = False
        default_epochs = 3
        default_samples = 200
        default_eval_samples = 100
    elif args.medium:
        # 중간 모드 (5개 핵심 조합만)
        fast_test_mode = False
        medium_test_mode = True
        default_epochs = args.epochs if args.epochs else 10
        default_samples = args.samples if args.samples else 1000
        default_eval_samples = args.eval_samples if args.eval_samples else 200
    else:
        # 본격 학습 모드 (기본값) - 전체 10개 조합
        fast_test_mode = False
        medium_test_mode = False
        default_epochs = args.epochs if args.epochs else 10  # 10 epoch
        default_samples = args.samples if args.samples else 1000  # 1000개 샘플 사용
        default_eval_samples = args.eval_samples if args.eval_samples else 200  # 200개 평가 샘플
    
    epochs = args.epochs if args.epochs else default_epochs
    samples = args.samples if args.samples else default_samples
    eval_samples = args.eval_samples if args.eval_samples else default_eval_samples
    
    print("=" * 60)
    print("가중치 하이퍼파라미터 자동 튜닝 시작")
    print("=" * 60)
    
    if fast_test_mode:
        print("[FAST] 초고속 테스트 모드 활성화")
        print(f"   - 학습 샘플: {samples}개")
        print(f"   - 학습 Epoch: {epochs}개")
        print(f"   - 평가 샘플: {eval_samples}개")
    elif medium_test_mode:
        print("[MEDIUM] 중간 모드 활성화 (5개 핵심 조합만)")
        print(f"   - 학습 샘플: {samples}개 (전체의 약 {samples/8557*100:.1f}%)")
        print(f"   - 학습 Epoch: {epochs}개")
        print(f"   - 평가 샘플: {eval_samples}개")
        print(f"   - 예상 시간: 약 1.5-2시간 (RTX 3070 기준)")
    else:
        print("[START] 본격 학습 모드 활성화 (튜닝용 - 빠른 속도)")
        if samples is None:
            print(f"   - 학습 샘플: 전체 데이터셋")
        else:
            print(f"   - 학습 샘플: {samples}개 (전체의 약 {samples/8557*100:.1f}%)")
        print(f"   - 학습 Epoch: {epochs}개")
        print(f"   - 평가 샘플: {eval_samples}개")
        print(f"   [WARN]  참고: 최종 가중치 선택 후에는 전체 데이터셋 + 50 epoch로 재학습 권장")
    
    # 가중치 조합 정의
    all_configs = define_weight_configs(fast_test=fast_test_mode, medium_test=medium_test_mode)
    
    # 특정 조합만 선택
    if args.configs:
        all_configs = [cfg for cfg in all_configs if cfg.name in args.configs]
        print(f"선택된 조합: {[cfg.name for cfg in all_configs]}")
    
    print(f"\n총 {len(all_configs)}개 조합 테스트 예정")
    
    # 결과 저장용
    all_results = {}
    
    for i, weight_config in enumerate(all_configs, 1):
            print(f"\n\n{'#'*60}")
            print(f"조합 {i}/{len(all_configs)}: {weight_config.name}")
            print(f"{'#'*60}")
            
            # 이미 완료된 조합인지 확인
            eval_json = f'./logs/eval_{weight_config.name}.json'
            checkpoint_path = f'./checkpoints/best_mlp_phase1_{weight_config.name}.pt'
            
            # 평가 결과가 있으면 건너뛰기
            if os.path.exists(eval_json):
                print(f"[SKIP] 이미 완료된 조합입니다. 결과를 로드합니다: {eval_json}")
                result = load_evaluation_results(eval_json)
                if result:
                    all_results[weight_config.name] = result
                    print(f"[OK] 결과 로드 완료: {weight_config.name}")
                    continue
                else:
                    print(f"[RETRY] 결과 파일이 손상되었습니다. 다시 실행합니다.")
            
            # 체크포인트가 있으면 학습 건너뛰고 평가만 실행
            skip_training_this = False
            if os.path.exists(checkpoint_path):
                print(f"[SKIP] 학습 체크포인트가 있습니다. 학습을 건너뛰고 평가만 실행합니다: {checkpoint_path}")
                skip_training_this = True
            
            # train.py 자동 수정
            modify_train_config_safe(weight_config.name, weight_config, 
                                    quick_test_samples=samples, 
                                    quick_test_epochs=epochs)
            
            # 학습 실행 (체크포인트가 없거나 건너뛰기 옵션이 없을 때만)
            if not args.skip_training and not skip_training_this:
                success = run_training(weight_config.name, quick_test=args.quick_test, epochs=epochs)
                if not success:
                    print(f"[WARN]  학습 실패로 인해 평가 건너뜀: {weight_config.name}")
                    continue
            elif skip_training_this:
                # 체크포인트를 best_mlp_phase1.pt로 복사 (evaluation.py가 이 파일을 사용)
                shutil.copy2(checkpoint_path, './checkpoints/best_mlp_phase1.pt')
                print(f"[OK] 체크포인트 복사 완료: {checkpoint_path} -> best_mlp_phase1.pt")
            
            # 평가 실행 (체크포인트 경로 지정)
            eval_checkpoint = checkpoint_path if os.path.exists(checkpoint_path) else None
            eval_json = run_evaluation(weight_config.name, checkpoint_path=eval_checkpoint, max_samples=eval_samples)
            
            if eval_json and os.path.exists(eval_json):
                result = load_evaluation_results(eval_json)
                all_results[weight_config.name] = result
            else:
                print(f"[WARN]  평가 결과 없음: {weight_config.name}")
                all_results[weight_config.name] = None
            
            # 체크포인트 백업 (다음 조합을 위해)
            checkpoint_src = './checkpoints/best_mlp_phase1.pt'
            checkpoint_dst = f'./checkpoints/best_mlp_phase1_{weight_config.name}.pt'
            if os.path.exists(checkpoint_src):
                shutil.copy2(checkpoint_src, checkpoint_dst)
                print(f"[OK] 체크포인트 백업: {checkpoint_dst}")
    
    # train.py 원본 복원
    restore_train_config()
    print("\ntrain.py 원본 복원 완료")
    
    # 결과 비교
    comparison = compare_results(all_results)
    
    # 리포트 저장
    save_comparison_report(comparison, all_configs)
    
    print("\n" + "=" * 60)
    print("하이퍼파라미터 튜닝 완료!")
    print("=" * 60)


if __name__ == '__main__':
    main()

