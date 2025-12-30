import torch
import os

# 베스트 모델 체크포인트 확인
best_path = './checkpoints/best_mlp_phase1.pt'
if os.path.exists(best_path):
    checkpoint = torch.load(best_path, map_location='cpu')
    best_epoch = checkpoint.get('epoch', 'unknown')
    best_val_loss = checkpoint.get('val_loss', 'unknown')
    
    print(f'베스트 모델 정보:')
    print(f'  - Epoch: {best_epoch}')
    print(f'  - Validation Loss: {best_val_loss:.4f}')
    
    # 최근 체크포인트와 비교
    import glob
    checkpoints = glob.glob('./checkpoints/mlp_phase1_epoch_*.pt')
    if checkpoints:
        # epoch 번호 추출 및 정렬
        epoch_checkpoints = []
        for cp in checkpoints:
            try:
                epoch_num = int(cp.split('epoch_')[1].split('.pt')[0])
                epoch_checkpoints.append((epoch_num, cp))
            except:
                continue
        
        epoch_checkpoints.sort(key=lambda x: x[0])
        
        if epoch_checkpoints:
            last_epoch, last_path = epoch_checkpoints[-1]
            print(f'\n최근 저장된 체크포인트: Epoch {last_epoch}')
            print(f'베스트 모델 이후 {last_epoch - best_epoch} epoch 학습됨')
            
            if last_epoch - best_epoch >= 15:
                print(f'\n[WARN] 베스트 모델 이후 15 epoch 이상 지났습니다.')
                print(f'   조기 종료(patience=15)가 작동했을 가능성이 높습니다.')
                print(f'   → 40대 에포크까지 학습하는 것으로 충분할 수 있습니다.')
            elif last_epoch - best_epoch >= 10:
                print(f'\n[WARN] 베스트 모델 이후 10 epoch 이상 지났습니다.')
                print(f'   → 검증 손실 개선이 멈춘 상태일 가능성이 있습니다.')
            else:
                print(f'\n[OK] 베스트 모델 이후 {last_epoch - best_epoch} epoch만 지났습니다.')
                print(f'   → 추가 학습 여지가 있을 수 있습니다.')
else:
    print('베스트 모델 체크포인트를 찾을 수 없습니다.')

