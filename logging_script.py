# logging_script.py - Training Logging Utilities

import os
import json
from datetime import datetime
from typing import Dict, List, Any, Optional


class TrainingLogger:
    """학습 중 손실 함수 및 지표를 기록하는 유틸리티 클래스"""
    
    def __init__(self, log_dir: str):
        """
        Args:
            log_dir: 로그 파일이 저장될 디렉터리 경로
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        # JSON 파일 경로
        self.history_file = os.path.join(log_dir, 'phase1_history.json')
        self.live_metrics_file = os.path.join(log_dir, 'live_metrics.txt')
        
        # 학습 기록 리스트
        self.history: List[Dict[str, Any]] = []
    
    def load_history(self) -> List[Dict[str, Any]]:
        """기존 학습 기록 로드"""
        if os.path.exists(self.history_file) and os.path.getsize(self.history_file) > 2:
            try:
                with open(self.history_file, 'r', encoding='utf-8') as f:
                    self.history = json.load(f)
                return self.history
            except Exception as e:
                print(f"[WARN]  기존 기록 로드 실패: {e}")
                return []
        return []
    
    def save_history(self):
        """전체 학습 기록을 JSON 파일로 저장"""
        try:
            with open(self.history_file, 'w', encoding='utf-8') as f:
                json.dump(self.history, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[WARN]  기록 저장 실패: {e}")
    
    def add_epoch_record(self, 
                         epoch: int,
                         train_loss: Dict[str, float],
                         val_loss: Optional[Dict[str, float]] = None,
                         identity_weight: float = 0.0,
                         learning_rate: float = 0.0,
                         additional_info: Optional[Dict[str, Any]] = None):
        """
        Epoch별 학습 기록 추가
        
        Args:
            epoch: 현재 epoch 번호
            train_loss: 학습 손실 딕셔너리
            val_loss: 검증 손실 딕셔너리 (선택)
            identity_weight: 현재 Identity Loss 가중치 (단계적 학습용)
            learning_rate: 현재 학습률
            additional_info: 추가 정보 (선택)
        """
        record = {
            'epoch': epoch,
            'timestamp': datetime.now().isoformat(),
            'train_loss': train_loss,
            'val_loss': val_loss if val_loss else {},
            'identity_weight': identity_weight,
            'learning_rate': learning_rate
        }
        
        if additional_info:
            record['additional_info'] = additional_info
        
        self.history.append(record)
        self.save_history()  # 매 epoch마다 저장 (안전성)
    
    def write_live_metrics(self, 
                          epoch: int, 
                          step: int, 
                          total_steps: int, 
                          loss_dict: Dict[str, float]):
        """
        최신 학습 상태를 한 줄로 기록 (live_metrics.txt)
        
        Args:
            epoch: 현재 epoch 번호
            step: 현재 배치 번호
            total_steps: 전체 배치 수
            loss_dict: 손실 딕셔너리
        """
        try:
            metrics_line = (
                f"epoch={epoch} step={step}/{total_steps} "
                f"loss={loss_dict.get('total', 0):.4f} "
                f"latent={loss_dict.get('latent', 0):.4f} "
                f"lpips={loss_dict.get('lpips', 0):.4f} "
                f"kl={loss_dict.get('kl', 0):.4f} "
                f"identity={loss_dict.get('identity', 0):.4f}"
            )
            
            # 파일 덮어쓰기 (항상 최신 한 줄만 유지)
            with open(self.live_metrics_file, 'w', encoding='utf-8') as f:
                f.write(metrics_line)
        except Exception as e:
            print(f"[WARN]  live metrics 기록 실패: {e}")
    
    def get_epoch_record(self, epoch: int) -> Optional[Dict[str, Any]]:
        """특정 epoch의 기록 가져오기"""
        for record in self.history:
            if record.get('epoch') == epoch:
                return record
        return None
    
    def get_best_epoch(self, metric: str = 'val_loss', minimize: bool = True) -> Optional[Dict[str, Any]]:
        """
        특정 지표 기준으로 최고 epoch 찾기
        
        Args:
            metric: 지표 이름 (예: 'val_loss', 'train_loss', 'total')
            minimize: True면 최소값, False면 최대값
        
        Returns:
            최고 epoch의 기록 또는 None
        """
        if not self.history:
            return None
        
        best_record = None
        best_value = None
        
        for record in self.history:
            val_loss = record.get('val_loss', {})
            if metric in val_loss:
                value = val_loss[metric]
            elif metric in record.get('train_loss', {}):
                value = record['train_loss'][metric]
            else:
                continue
            
            if best_value is None:
                best_value = value
                best_record = record
            else:
                if minimize and value < best_value:
                    best_value = value
                    best_record = record
                elif not minimize and value > best_value:
                    best_value = value
                    best_record = record
        
        return best_record
    
    def print_summary(self):
        """학습 기록 요약 출력"""
        if not self.history:
            print("📊 학습 기록이 없습니다.")
            return
        
        print(f"\n📊 학습 기록 요약:")
        print(f"  - 총 epoch: {len(self.history)}")
        print(f"  - Epoch 범위: {min(r['epoch'] for r in self.history)} ~ {max(r['epoch'] for r in self.history)}")
        
        # 최고 검증 손실 epoch
        best_record = self.get_best_epoch('total', minimize=True)
        if best_record:
            print(f"  - 최고 모델: Epoch {best_record['epoch']} (Val Loss: {best_record.get('val_loss', {}).get('total', 'N/A'):.4f})")


# 편의 함수들
def write_live_metrics(log_dir: str, epoch: int, step: int, total_steps: int, loss_dict: Dict[str, float]):
    """
    최신 학습 상태를 한 줄로 기록 (기존 함수와 호환성 유지)
    
    Args:
        log_dir: 로그 디렉터리 경로
        epoch: 현재 epoch 번호
        step: 현재 배치 번호
        total_steps: 전체 배치 수
        loss_dict: 손실 딕셔너리
    """
    logger = TrainingLogger(log_dir)
    logger.write_live_metrics(epoch, step, total_steps, loss_dict)

