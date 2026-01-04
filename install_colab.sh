#!/bin/bash
# Colab용 패키지 설치 스크립트

echo "🔍 CUDA 버전 확인 중..."
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')" 2>/dev/null || echo "PyTorch가 설치되지 않았습니다."

echo "📦 PyTorch 설치 중 (CUDA 12.1)..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "📦 나머지 패키지 설치 중..."
pip install -r requirements_colab.txt

echo "✅ 설치 완료!"
python -c "import torch; import lpips; print(f'✅ PyTorch: {torch.__version__}'); print(f'✅ LPIPS: {lpips.__version__}'); print(f'✅ CUDA: {torch.cuda.is_available()}')"



