"""
Top-level torch_utils wrapper for legacy StyleGAN2 imports.

StyleGAN2의 일부 코드(예: legacy.py, training.networks)는
`from torch_utils import misc, persistence` 형태로 임포트합니다.
우리 프로젝트 구조에서는 `stylegan2.torch_utils` 아래에 실제 구현이 있으므로,
해당 서브모듈들을 다시 내보내어 기존 코드가 수정 없이 동작하도록 합니다.
"""

from stylegan2.torch_utils import misc
from stylegan2.torch_utils import persistence

__all__ = ["misc", "persistence"]

