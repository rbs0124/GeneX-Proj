## GeneX
부모 얼굴 이미지로 자녀 얼굴을 생성하는 StyleGAN2 기반 모델 (팀 프로젝트, 2025.10 ~ 2026.07)
- 담당: 데이터 전처리(가족 이미지 매핑, 얼굴 정렬), 모델 학습·평가

---

<h1 align="center">🧬 GeneX-Proj 🧬</h1>
<p align="center">
  <strong>부모 얼굴 이미지로부터 자식 얼굴을 예측하는 딥러닝 모델</strong>
</p>
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.x%20(CUDA%2012.1)-orange.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/CUDA-12.1-brightgreen.svg" alt="CUDA">
</p>

> 이 프로젝트는 부모 얼굴 이미지 쌍으로부터 자식 얼굴 이미지를 예측하고 생성하는 딥러닝 모델입니다. DNA-Net 아키텍처를 기반으로 하며, 유전적 요소를 시뮬레이션하여 사실적이고 다양한 자식 얼굴을 생성하는 것을 목표로 합니다.

---

## 💾 사전 준비 (Prerequisites)

모델 학습 및 실행에 앞서 프로젝트 코드를 다운로드하고, 필요한 데이터셋과 가중치 파일을 준비해야 합니다.

### 1. 프로젝트 클론 (Git Clone)

```bash
git clone [https://github.com/Youkwol/GeneX-Proj.git](https://github.com/Youkwol/GeneX-Proj.git)
cd GeneX-Proj
```

### 2. 데이터셋 및 모델 다운로드

1.  아래 링크에서 `data.zip`과 `pretrained_models.zip` 두 개의 파일을 다운로드합니다.
    * **데이터셋 및 사전학습 모델**: `https://drive.google.com/drive/folders/1Nx0-hS4Q1jjv3FhnpFjWS3y1K0rHAlUm?usp=sharing`

2.  다운로드한 두 파일(`data.zip`, `pretrained_models.zip`)의 압축을 해제합니다.

3.  압축 해제 후 생성된 `data` 폴더와 `pretrained_models` 폴더를 프로젝트 최상위 폴더(`GeneX-Proj/`) 안에 아래와 같은 구조로 위치시킵니다.

    ```
    GeneX-Proj/
    ├── data/               <-- 압축 해제한 폴더
    ├── pretrained_models/  <-- 압축 해제한 폴더
    ├── e4e/
    ├── stylegan2/
    ├── train.py
    └── ...
    ```

---

## 🛠️ 개발 환경 설정 (Environment Setup)

이 프로젝트를 실행하기 위한 개발 환경 설정 방법입니다.

### 1. Anaconda 설치 (Python 3.10)

가상 환경 관리를 위해 **Anaconda**를 설치합니다.

1.  **Anaconda 다운로드**: [아나콘다 공식 홈페이지](https://www.anaconda.com/products/distribution)에서 최신 버전을 다운로드하여 설치합니다.
2.  **가상 환경 생성**: `Anaconda Prompt`를 실행한 후, 다음 명령어로 **Python 3.10** 버전의 `genex` 가상 환경을 생성합니다.
    ```bash
    conda create --name genex python=3.10
    ```
3.  **가상 환경 활성화**:
    ```bash
    conda activate genex
    ```

### 2. NVIDIA CUDA Toolkit 설치 (버전 12.1)

GPU 가속을 위해 **CUDA Toolkit 12.1** 버전을 설치합니다.

1.  **CUDA Toolkit 12.1 다운로드**: [NVIDIA CUDA Toolkit 아카이브](https://developer.nvidia.com/cuda-12-1-0-download-archive) 페이지에서 `Windows` → `x86_64` → `exe (local)`을 선택하여 다운로드합니다.
2.  **설치**: 다운로드한 파일을 실행하여 **빠른 설치(Express)** 옵션으로 진행합니다.
3.  **재부팅**: 설치 완료 후 **컴퓨터를 재부팅**합니다.

### 3. Visual Studio Build Tools 2019 설치 (C++ 컴파일러)

CUDA 코드 컴파일을 위해 **Visual Studio Build Tools 2019**를 설치합니다.

1.  **다운로드 가이드**: 다음 YouTube 채널에서 설명하는 방법으로 Visual Studio Build Tools 2019를 다운로드합니다: [https://www.youtube.com/watch?v=lW_xccf8uFA](https://www.youtube.com/watch?v=lW_xccf8uFA)
2.  **설치**: `Visual Studio Installer`실행 후 **'C++를 사용한 데스크톱 개발'** 워크로드를 **반드시 체크**하여 설치/수정합니다.
3.  **재부팅**: 설치가 완료되면 컴퓨터를 **재부팅**합니다.

### 4. PyTorch 및 프로젝트 라이브러리 설치

1.  **x64 개발자 터미널 실행**: Windows 시작 메뉴에서 **`x64 Native Tools Command Prompt for VS 2019`**를 정확히 검색하여 실행합니다.

2.  **가상 환경 활성화 및 폴더 이동**:
    ```bash
    # 가상 환경 활성화
    conda activate genex

    # (이미 프로젝트 폴더 안에 있다면 이 명령어는 생략)
    cd /path/to/GeneX-Proj
    ```

3.  **필수 라이브러리 설치**:
    -   먼저 **PyTorch**를 `CUDA 12.1` 버전에 맞게 설치합니다. [공식 홈페이지](https://pytorch.org/get-started/locally/)에서 설치 명령어를 확인하세요.
      ```bash
      # PyTorch 설치 예시 명령어
      pip3 install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)
      ```
    -   그 다음, `requirements.txt` 파일에 있는 나머지 라이브러리들을 설치합니다.
      ```bash
      pip install -r requirements.txt
      ```

4.  **GPU 인식 확인**: 아래 명령어로 PyTorch가 GPU를 올바르게 인식하는지 확인합니다. `True`가 출력되어야 합니다.
    ```bash
    python -c "import torch; print(torch.cuda.is_available())"
    ```

---

## 🚀 프로젝트 실행 (How to Run)

모든 환경 설정이 완료되었다면, 다음 순서로 프로젝트를 실행할 수 있습니다.

1.  **`x64 Native Tools Command Prompt for VS 2019`** 터미널을 실행하고, `conda activate genex`로 가상 환경을 활성화합니다.

2.  **데이터 매핑 파일 생성 (최초 1회)**:
    ```bash
    python build_map.py --data_path ./data/FF-Database
    ```

3.  **모델 학습 시작**:
    ```bash
    python train.py
    ```