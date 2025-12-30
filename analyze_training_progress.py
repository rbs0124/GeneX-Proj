#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
학습 기록 분석 스크립트
각 세션별로 loss 변화를 추적하고, 학습이 느려지거나 멈춘 시점을 찾습니다.
"""

import json
import os
from collections import defaultdict
from datetime import datetime

def analyze_training_history(history_file='logs/phase1_history.json'):
    """학습 기록을 분석하여 진행 상황을 파악"""
    
    if not os.path.exists(history_file):
        print(f"[ERROR] 파일을 찾을 수 없습니다: {history_file}")
        return
    
    with open(history_file, 'r', encoding='utf-8') as f:
        history = json.load(f)
    
    print("="*80)
    print("학습 기록 분석 결과")
    print("="*80)
    print()
    
    # 세션별로 그룹화 (타임스탬프 기준으로)
    sessions = defaultdict(list)
    
    for entry in history:
        timestamp = entry.get('timestamp', '')
        # 타임스탬프를 날짜로 변환하여 세션 구분
        try:
            dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00') if 'Z' in timestamp else timestamp)
            session_key = dt.strftime('%Y-%m-%d')
        except:
            session_key = 'unknown'
        
        sessions[session_key].append(entry)
    
    # 각 세션별로 정렬 (epoch 순서대로)
    for session_key in sessions:
        sessions[session_key].sort(key=lambda x: x.get('epoch', 0))
    
    print(f"총 {len(sessions)}개의 학습 세션을 발견했습니다.\n")
    
    # 각 세션 분석
    for session_date, entries in sorted(sessions.items()):
        print(f"\n{'='*80}")
        print(f"세션: {session_date} (총 {len(entries)}개 epoch 기록)")
        print(f"{'='*80}")
        
        if len(entries) < 2:
            print("  [INFO] 기록이 부족하여 분석 불가")
            continue
        
        # Loss 변화 추적
        train_losses = [e['train_loss']['total'] for e in entries]
        val_losses = [e['val_loss']['total'] for e in entries]
        epochs = [e['epoch'] for e in entries]
        
        print(f"\nEpoch별 Loss 변화:")
        print(f"{'Epoch':<8} {'Train Loss':<15} {'Val Loss':<15} {'개선 여부':<15}")
        print("-" * 60)
        
        prev_val_loss = None
        improvements = 0
        stagnations = 0
        regressions = 0
        
        for i, (epoch, train_loss, val_loss) in enumerate(zip(epochs, train_losses, val_losses)):
            if prev_val_loss is not None:
                diff = prev_val_loss - val_loss
                if diff > 0.001:  # 0.001 이상 개선
                    status = f"[개선] +{diff:.4f}"
                    improvements += 1
                elif diff < -0.001:  # 0.001 이상 악화
                    status = f"[악화] {diff:.4f}"
                    regressions += 1
                else:  # 변화 없음
                    status = f"[정체] {diff:.4f}"
                    stagnations += 1
            else:
                status = "[시작]"
            
            print(f"{epoch:<8} {train_loss:<15.4f} {val_loss:<15.4f} {status}")
            prev_val_loss = val_loss
        
        # 통계 요약
        print(f"\n[통계 요약]")
        print(f"  - 총 Epoch: {len(entries)}")
        print(f"  - 개선 횟수: {improvements}")
        print(f"  - 정체 횟수: {stagnations}")
        print(f"  - 악화 횟수: {regressions}")
        
        # 학습 속도 분석
        if len(entries) >= 3:
            early_improvement = val_losses[1] - val_losses[0]  # 초기 개선
            mid_improvement = val_losses[-1] - val_losses[len(val_losses)//2]  # 중반 개선
            late_improvement = val_losses[-1] - val_losses[-2] if len(val_losses) >= 2 else 0  # 최근 개선
            
            print(f"\n[학습 속도 분석]")
            print(f"  - 초기 개선 (Epoch {epochs[0]} -> {epochs[1]}): {early_improvement:.4f}")
            if len(val_losses) >= 3:
                mid_idx = len(val_losses) // 2
                print(f"  - 중반 개선 (Epoch {epochs[mid_idx-1]} -> {epochs[mid_idx]}): {mid_improvement:.4f}")
            if len(val_losses) >= 2:
                print(f"  - 최근 개선 (Epoch {epochs[-2]} -> {epochs[-1]}): {late_improvement:.4f}")
            
            # 학습이 느려진 시점 판단
            if late_improvement > -0.001 and len(val_losses) >= 3:
                print(f"\n  [경고] 최근 epoch에서 개선이 거의 없거나 악화되었습니다.")
                print(f"         Epoch {epochs[-2]} 이후 학습이 정체되었을 가능성이 있습니다.")
        
        # 최고 성능 epoch
        best_idx = min(range(len(val_losses)), key=lambda i: val_losses[i])
        print(f"\n[최고 성능]")
        print(f"  - Epoch {epochs[best_idx]}: Val Loss = {val_losses[best_idx]:.4f}")
        if best_idx < len(epochs) - 1:
            print(f"  - 이후 {len(epochs) - best_idx - 1}개 epoch 동안 개선 없음")
    
    # 전체 통계
    print(f"\n\n{'='*80}")
    print("전체 통계 요약")
    print(f"{'='*80}")
    
    all_epochs = [e['epoch'] for e in history]
    all_val_losses = [e['val_loss']['total'] for e in history]
    
    if all_epochs:
        print(f"  - 최대 Epoch: {max(all_epochs)}")
        print(f"  - 최소 Val Loss: {min(all_val_losses):.4f}")
        print(f"  - 평균 Val Loss: {sum(all_val_losses)/len(all_val_losses):.4f}")
        
        # Epoch별 평균 loss
        epoch_groups = defaultdict(list)
        for entry in history:
            epoch = entry['epoch']
            epoch_groups[epoch].append(entry['val_loss']['total'])
        
        print(f"\n  Epoch별 평균 Val Loss:")
        for epoch in sorted(epoch_groups.keys()):
            avg_loss = sum(epoch_groups[epoch]) / len(epoch_groups[epoch])
            print(f"    - Epoch {epoch}: {avg_loss:.4f} (기록 {len(epoch_groups[epoch])}개)")

if __name__ == '__main__':
    analyze_training_history()

