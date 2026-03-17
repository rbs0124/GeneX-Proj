"""
Wrapper module for legacy pickles that import `torch_utils.persistence`.

실제 구현은 `stylegan2.torch_utils.persistence`에 있으므로,
여기서는 자주 쓰이는 심볼과, 특히 pickling에 필요한
`_reconstruct_persistent_obj` 를 명시적으로 재노출한다.
"""

from stylegan2.torch_utils import persistence as _p
from stylegan2.torch_utils.persistence import (  # noqa: F401
    persistent_class,
    is_persistent,
    import_hook,
)

# pickle이 찾는 정확한 이름을 이 모듈 네임스페이스에 바인딩
_reconstruct_persistent_obj = _p._reconstruct_persistent_obj

__all__ = [
    "persistent_class",
    "is_persistent",
    "import_hook",
    "_reconstruct_persistent_obj",
]

