"""Shared pytest fixtures/helpers for the bi-marlin test-suite.

GPU tests skip cleanly on CPU-only machines: the FP16 module uses a
module-level ``skipif`` on CUDA availability, the BF16 module additionally
requires compute capability >= 8.0 (SM80+) via the ``require_cc8`` fixture.
"""

import pytest
import torch

# Small shape for the fast ``-m small`` smoke test (see tests/test_bi_marlin.py).
SMALL_SHAPE = (512, 512)


def cuda_available() -> bool:
    return torch.cuda.is_available()


def cc_at_least_8() -> bool:
    """True iff a CUDA device with compute capability >= 8.0 is present."""
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.get_device_capability()[0] >= 8
    except Exception:  # noqa: BLE001 - capability probe must never fail test collection
        return False


@pytest.fixture(autouse=True)
def seed():
    """Deterministic RNG seed for every test (CPU + CUDA generators)."""
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    yield


@pytest.fixture
def small_shape():
    return SMALL_SHAPE


@pytest.fixture
def require_cuda():
    if not cuda_available():
        pytest.skip("CUDA required")


@pytest.fixture
def require_cc8():
    if not cuda_available():
        pytest.skip("CUDA required")
    cc = torch.cuda.get_device_capability()
    if cc[0] < 8:
        pytest.skip(f"BF16 path needs SM80+ (device CC {cc[0]}.{cc[1]})")


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "small: fast smoke subset (small shapes); run with `pytest -m small`",
    )
