#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
가장 긴 학습 세션을 찾아서 상세 분석
"""

import json
import os
from collections import defaultdict
from datetime import datetime

def find_longest_session(history_file='logs/phase1_history.json'):
    """가장 긴 학습 세션을 찾아서 분석"""
    
    with open(history_file, 'r', encoding='utf-8') as f:
        history = json.load(f)
    
    # 타임스탬프 기준으로 연속된 세션 찾기
    # 같은 날짜에 연속된 epoch가 있으면 같은 세션으로 간주
    sessions = []
    current_session = []
    
    sorted_history = sorted(history, key=lambda x: x.get('timestamp', ''))
    
    for i, entry in enumerate(sorted_history):
        if not current_session:
            current_session.append(entry)
        else:
            # 이전 entry와 비교
            prev_entry = current_session[-1]
            prev_epoch = prev_entry.get('epoch', 0)
            curr_epoch = entry.get('epoch', 0)
            
            # 연속된 epoch이거나 같은 epoch이면 같은 세션
            if curr_epoch == prev_epoch or curr_epoch == prev_epoch + 3:
                current_session.append(entry)
            else:
                # 세션 종료, 새 세션 시작
                if len(current_session) > 0:
                    sessions.append(current_session)
                current_session = [entry]
    
    if current_session:
        sessions.append(current_session)
    
    # 가장 긴 세션 찾기
    longest_session = max(sessions, key=len) if sessions else []
    
    print("="*80)
    print("가장 긴 학습 세션 분석")
    print("="*80)
    print(f"총 {len(longest_session)}개의 epoch 기록\n")
    
    if len(longest_session) == 0:
        print("분석할 세션이 없습니다.")
        return
    
    # Epoch별로 그룹화 (같은 epoch의 여러 기록이 있을 수 있음)
    epoch_data = defaultdict(list)
    for entry in longest_session:
        epoch = entry.get('epoch', 0)
        epoch_data[epoch].append(entry)
    
    # 각 epoch의 평균 loss 계산
    print(f"{'Epoch':<8} {'Train Loss':<15} {'Val Loss':<15} {'개선량':<15} {'상태':<20}")
    print("-" * 80)
    
    prev_avg_val = None
    improvements = []
    stagnations = []
    
    for epoch in sorted(epoch_data.keys()):
        entries = epoch_data[epoch]
        avg_train = sum(e['train_loss']['total'] for e in entries) / len(entries)
        avg_val = sum(e['val_loss']['total'] for e in entries) / len(entries)
        
        if prev_avg_val is not None:
            improvement = prev_avg_val - avg_val
            if improvement > 0.005:  # 0.005 이상 개선
                status = "[큰 개선]"
                improvements.append((epoch, improvement))
            elif improvement > 0.001:  # 0.001 이상 개선
                status = "[개선]"
                improvements.append((epoch, improvement))
            elif improvement < -0.001:  # 악화
                status = "[악화]"
            else:  # 정체
                status = "[정체]"
                stagnations.append((epoch, improvement))
        else:
            improvement = 0
            status = "[시작]"
        
        print(f"{epoch:<8} {avg_train:<15.4f} {avg_val:<15.4f} {improvement:>+14.4f} {status}")
        prev_avg_val = avg_val
    
    # 분석 결과
    print("\n" + "="*80)
    print("학습 진행 분석")
    print("="*80)
    
    if improvements:
        print("\n[주요 개선 시점]")
        for epoch, imp in improvements:
            print(f"  - Epoch {epoch}: {imp:.4f} 개선")
    
    if stagnations:
        print("\n[정체 시점]")
        for epoch, stg in stagnations:
            print(f"  - Epoch {epoch}: {stg:.4f} 변화 (거의 없음)")
    
    # 학습이 느려진 시점 판단
    if len(epoch_data) >= 3:
        epochs_sorted = sorted(epoch_data.keys())
        early_epochs = epochs_sorted[:len(epochs_sorted)//3]
        mid_epochs = epochs_sorted[len(epochs_sorted)//3:2*len(epochs_sorted)//3]
        late_epochs = epochs_sorted[2*len(epochs_sorted)//3:]
        
        def get_avg_loss(epoch_list):
            losses = []
            for ep in epoch_list:
                entries = epoch_data[ep]
                losses.extend([e['val_loss']['total'] for e in entries])
            return sum(losses) / len(losses) if losses else 0
        
        early_avg = get_avg_loss(early_epochs)
        mid_avg = get_avg_loss(mid_epochs)
        late_avg = get_avg_loss(late_epochs)
        
        print(f"\n[학습 단계별 평균 Val Loss]")
        print(f"  - 초기 (Epoch {early_epochs[0]}-{early_epochs[-1]}): {early_avg:.4f}")
        print(f"  - 중반 (Epoch {mid_epochs[0]}-{mid_epochs[-1]}): {mid_avg:.4f}")
        print(f"  - 후반 (Epoch {late_epochs[0]}-{late_epochs[-1]}): {late_avg:.4f}")
        
        early_to_mid = early_avg - mid_avg
        mid_to_late = mid_avg - late_avg
        
        print(f"\n[개선 속도]")
        print(f"  - 초기 -> 중반: {early_to_mid:+.4f}")
        print(f"  - 중반 -> 후반: {mid_to_late:+.4f}")
        
        if mid_to_late < 0.01:  # 후반에 거의 개선 없음
            print(f"\n  [결론] Epoch {late_epochs[0]} 이후 학습이 크게 느려졌습니다.")
            print(f"         이 시점 이후로는 개선이 거의 없거나 매우 느립니다.")
    
    # 최고 성능 epoch
    best_epoch = min(epoch_data.keys(), 
                     key=lambda ep: sum(e['val_loss']['total'] for e in epoch_data[ep]) / len(epoch_data[ep]))
    best_avg_val = sum(e['val_loss']['total'] for e in epoch_data[best_epoch]) / len(epoch_data[best_epoch])
    
    print(f"\n[최고 성능]")
    print(f"  - Epoch {best_epoch}: Val Loss = {best_avg_val:.4f}")
    
    last_epoch = max(epoch_data.keys())
    if last_epoch > best_epoch:
        last_avg_val = sum(e['val_loss']['total'] for e in epoch_data[last_epoch]) / len(epoch_data[last_epoch])
        print(f"  - 마지막 Epoch {last_epoch}: Val Loss = {last_avg_val:.4f}")
        print(f"  - Epoch {best_epoch} 이후 {last_epoch - best_epoch}개 epoch 동안 개선 없음")

if __name__ == '__main__':
    find_longest_session()

