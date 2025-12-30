import json
import os

# 히스토리 파일 확인
history_file = 'logs/phase1_history.json'
if os.path.exists(history_file) and os.path.getsize(history_file) > 2:
    with open(history_file, 'r', encoding='utf-8') as f:
        history = json.load(f)
    
    if history:
        epochs = [h['epoch'] for h in history]
        val_losses = [h['val_loss']['total'] for h in history]
        
        print(f'총 {len(epochs)}개 기록')
        print(f'에포크 범위: {min(epochs)} ~ {max(epochs)}')
        print(f'\n최근 10개 검증 손실:')
        for e, v in list(zip(epochs, val_losses))[-10:]:
            print(f'  Epoch {e}: {v:.4f}')
        
        best_idx = val_losses.index(min(val_losses))
        print(f'\n베스트 검증 손실: Epoch {epochs[best_idx]} ({min(val_losses):.4f})')
        
        # 최근 개선 여부 확인
        if len(val_losses) >= 5:
            recent_5 = val_losses[-5:]
            if min(recent_5) == recent_5[0]:  # 5 epoch 전보다 개선됨
                print(f'\n[OK] 최근 5 epoch 내 개선 있음')
            else:
                print(f'\n[WARN] 최근 5 epoch 내 개선 없음')
    else:
        print('히스토리가 비어있습니다.')
else:
    print('히스토리 파일이 없거나 비어있습니다.')

