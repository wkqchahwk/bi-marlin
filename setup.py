"""Optional setuptools build for the CUDA extension (metadata lives in
pyproject.toml). The extension is named ``bi_marlin_ext`` to match the
JIT fallback in ``bi_marlin._core`` (``TORCH_EXTENSION_NAME``).

Building the extension requires a local torch (+ CUDA) installation, so
use ``pip install --no-build-isolation``. Without torch/CUDA this script
degrades to a pure-Python setup so that metadata extraction (e.g. under
PEP 517 build isolation, where torch is absent) does not crash; the
resulting wheel then lacks the compiled extension and relies on the JIT
fallback in ``bi_marlin._core._load_ext``. This is standard but imperfect.
"""

import os

from setuptools import setup

try:
    import torch
    from torch.utils.cpp_extension import CUDAExtension
except Exception:  # noqa: BLE001 - torch missing in isolated build env; stay importable
    torch = None
    CUDAExtension = None


def _has_bf16():
    # BF16 kernel instantiations exist only for SM80+; enable them when the
    # target arch (env override or device) is >= 8.0. Mirrors _core._load_ext.
    arch_env = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
    if arch_env:
        for tok in arch_env.replace("+PTX", "").split(";"):
            digits = tok.strip().replace(".", "")
            if digits.isdigit() and int(digits) >= 80:
                return True
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


ext_modules = []
if torch is not None and CUDAExtension is not None and torch.cuda.is_available():
    cuda_flags = ["-O3", "-std=c++20"] + (["-DBI_HAS_BF16"] if _has_bf16() else [])
    c_flags = ["-O3", "-std=c++20"] + (["-DBI_HAS_BF16"] if _has_bf16() else [])
    ext_modules.append(
        CUDAExtension(
            name="bi_marlin_ext",
            sources=[
                "bi_marlin/csrc/marlin/marlin.cu",
                "bi_marlin/csrc/marlin/gptq_marlin_repack.cu",
                "bi_marlin/csrc/bi_marlin_binding.cu",
            ],
            include_dirs=["bi_marlin/csrc", "bi_marlin/csrc/marlin"],
            extra_compile_args={"cxx": c_flags, "nvcc": cuda_flags},
        )
    )

setup(
    packages=["bi_marlin"],
    package_data={"bi_marlin": ["csrc/**/*.*", "py.typed"]},
    ext_modules=ext_modules,
)
