# 공유 플래그: CUDA 커널 로딩 경고를 한 번만 출력
_cuda_kernel_warning_shown = False

def show_cuda_kernel_warning(error_msg):
    """CUDA 커널 로딩 실패 경고를 한 번만 출력"""
    global _cuda_kernel_warning_shown
    if not _cuda_kernel_warning_shown:
        _cuda_kernel_warning_shown = True
        print(f"Warning: Custom CUDA kernel failed to load, using native operations: {error_msg}")

