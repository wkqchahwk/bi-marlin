"""BI-Marlin — batch-invariant FP8 W8A16 Marlin kernels for vLLM.

Importing this package does not require CUDA or a GPU: the CUDA
extension is loaded lazily on first use (see ``bi_marlin._core``).
"""

from ._core import (
    PackedFP8,
    apply,
    apply_adaptive,
    apply_adaptive_virtual,
    apply_chunked,
    apply_chunked_cpp,
    apply_chunked_fast,
    apply_virtual,
    prepare_fp8_marlin,
)
from ._core import (
    _load_ext as _load_ext,
)
from ._version import __version__ as __version__

__all__ = [
    "PackedFP8",
    "apply",
    "apply_adaptive",
    "apply_adaptive_virtual",
    "apply_chunked",
    "apply_chunked_cpp",
    "apply_chunked_fast",
    "apply_virtual",
    "prepare_fp8_marlin",
]
