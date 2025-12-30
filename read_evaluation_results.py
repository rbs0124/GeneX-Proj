"""
평가 결과 JSON 파일 읽기 유틸리티
"""
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

def read_eval_json(file_path: str) -> Dict:
    """단일 평가 JSON 파일 읽기"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def read_tuning_report(file_path: str = "logs/hyperparameter_tuning_report.json") -> Dict:
    """하이퍼파라미터 튜닝 리포트 읽기"""
    if not os.path.exists(file_path):
        print(f"[WARN] 파일을 찾을 수 없습니다: {file_path}")
        return {}
    
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def print_eval_result(config_name: str, eval_data: Dict):
    """평가 결과를 보기 좋게 출력"""
    print(f"\n{'='*60}")
    print(f"조합: {config_name}")
    print(f"{'='*60}")
    
    print(f"\n[평가 샘플 수] {eval_data.get('num_samples', 'N/A')}개")
    
    print(f"\n[ArcFace 유사도]")
    arcface = eval_data.get('arcface_similarity', {})
    print(f"  - 생성 vs 실제 자식: {arcface.get('pred_vs_real', 0):.4f} (높을수록 좋음)")
    print(f"  - 생성 vs 아버지: {arcface.get('pred_vs_father', 0):.4f}")
    print(f"  - 생성 vs 어머니: {arcface.get('pred_vs_mother', 0):.4f}")
    print(f"  - 실제 vs 아버지: {arcface.get('real_vs_father', 0):.4f} (참고용)")
    print(f"  - 실제 vs 어머니: {arcface.get('real_vs_mother', 0):.4f} (참고용)")
    
    print(f"\n[Latent Space 메트릭]")
    latent = eval_data.get('latent_metrics', {})
    print(f"  - 생성 vs 부모 중점: {latent.get('pred_vs_midpoint', 0):.4f} (낮을수록 좋음)")
    print(f"  - 실제 vs 부모 중점: {latent.get('real_vs_midpoint', 0):.4f} (참고용)")
    print(f"  - 생성 vs 실제 거리: {latent.get('pred_vs_real_distance', 0):.4f} (낮을수록 좋음)")
    
    print(f"\n[FID 점수] {eval_data.get('fid_score', 0):.2f} (낮을수록 좋음)")

def compare_all_results():
    """모든 평가 결과 비교"""
    logs_dir = Path("logs")
    
    # 모든 eval_*.json 파일 찾기
    eval_files = sorted(logs_dir.glob("eval_*.json"))
    
    if not eval_files:
        print("[WARN] 평가 결과 파일을 찾을 수 없습니다.")
        return
    
    print(f"\n{'='*60}")
    print(f"전체 평가 결과 비교")
    print(f"{'='*60}")
    print(f"\n총 {len(eval_files)}개 조합의 결과를 찾았습니다.\n")
    
    results = []
    
    for eval_file in eval_files:
        config_name = eval_file.stem.replace("eval_", "")
        try:
            data = read_eval_json(str(eval_file))
            results.append((config_name, data))
        except Exception as e:
            print(f"[WARN] {eval_file.name} 읽기 실패: {e}")
            continue
    
    # 결과 정렬 (pred_vs_real 기준, 내림차순)
    results.sort(key=lambda x: x[1].get('arcface_similarity', {}).get('pred_vs_real', 0), reverse=True)
    
    # 요약 테이블 출력
    print(f"{'조합명':<20} {'Pred vs Real':<15} {'FID':<12} {'Pred vs Midpoint':<18}")
    print("-" * 70)
    
    for config_name, data in results:
        arcface = data.get('arcface_similarity', {})
        latent = data.get('latent_metrics', {})
        
        pred_vs_real = arcface.get('pred_vs_real', 0)
        fid = data.get('fid_score', 0)
        pred_vs_mid = latent.get('pred_vs_midpoint', 0)
        
        print(f"{config_name:<20} {pred_vs_real:<15.4f} {fid:<12.2f} {pred_vs_mid:<18.4f}")
    
    # 상세 결과 출력
    print(f"\n{'='*60}")
    print(f"상세 결과")
    print(f"{'='*60}")
    
    for config_name, data in results:
        print_eval_result(config_name, data)

def show_best_config():
    """가장 좋은 조합 찾기"""
    logs_dir = Path("logs")
    eval_files = sorted(logs_dir.glob("eval_*.json"))
    
    if not eval_files:
        print("[WARN] 평가 결과 파일을 찾을 수 없습니다.")
        return
    
    results = []
    
    for eval_file in eval_files:
        config_name = eval_file.stem.replace("eval_", "")
        try:
            data = read_eval_json(str(eval_file))
            arcface = data.get('arcface_similarity', {})
            pred_vs_real = arcface.get('pred_vs_real', 0)
            fid = data.get('fid_score', 999)
            
            # 종합 점수 계산 (Pred vs Real 70% + FID 30%, FID는 낮을수록 좋으므로 역수 사용)
            # FID를 0-1 범위로 정규화 (100 기준)
            normalized_fid = min(fid / 100.0, 1.0)
            composite_score = (pred_vs_real * 0.7) + ((1.0 - normalized_fid) * 0.3)
            
            results.append({
                'name': config_name,
                'pred_vs_real': pred_vs_real,
                'fid': fid,
                'composite_score': composite_score,
                'data': data
            })
        except Exception as e:
            continue
    
    if not results:
        print("[WARN] 유효한 결과가 없습니다.")
        return
    
    # 종합 점수 기준 정렬
    results.sort(key=lambda x: x['composite_score'], reverse=True)
    
    print(f"\n{'='*60}")
    print(f"최고 성능 조합")
    print(f"{'='*60}")
    
    best = results[0]
    print(f"\n[1위] {best['name']}")
    print(f"  - Pred vs Real: {best['pred_vs_real']:.4f}")
    print(f"  - FID: {best['fid']:.2f}")
    print(f"  - 종합 점수: {best['composite_score']:.4f}")
    
    print(f"\n[전체 순위]")
    for i, r in enumerate(results[:5], 1):
        print(f"  {i}. {r['name']:<20} 종합점수: {r['composite_score']:.4f} (Pred: {r['pred_vs_real']:.4f}, FID: {r['fid']:.2f})")

def main():
    """메인 함수"""
    import argparse
    
    parser = argparse.ArgumentParser(description="평가 결과 JSON 파일 읽기")
    parser.add_argument('--config', type=str, help='특정 조합명 (예: baseline, identity_heavy)')
    parser.add_argument('--compare', action='store_true', help='모든 결과 비교')
    parser.add_argument('--best', action='store_true', help='최고 성능 조합 찾기')
    
    args = parser.parse_args()
    
    if args.config:
        # 특정 조합 결과 보기
        file_path = f"logs/eval_{args.config}.json"
        if not os.path.exists(file_path):
            print(f"[FAIL] 파일을 찾을 수 없습니다: {file_path}")
            return
        
        data = read_eval_json(file_path)
        print_eval_result(args.config, data)
    
    elif args.best:
        # 최고 성능 조합 찾기
        show_best_config()
    
    elif args.compare:
        # 모든 결과 비교
        compare_all_results()
    
    else:
        # 기본: 모든 결과 비교
        compare_all_results()
        print(f"\n{'='*60}")
        print(f"사용법:")
        print(f"  python read_evaluation_results.py --config baseline    # 특정 조합 보기")
        print(f"  python read_evaluation_results.py --compare            # 모든 결과 비교")
        print(f"  python read_evaluation_results.py --best               # 최고 성능 조합 찾기")
        print(f"{'='*60}")

if __name__ == "__main__":
    main()

