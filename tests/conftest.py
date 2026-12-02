from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

R_DATA = Path(__file__).parent / "data" / "r"


def _gpu_available() -> bool:
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001 - any CuPy/CUDA failure means no usable GPU
        return False


HAS_GPU = _gpu_available()

DEVICES = [
    "cpu",
    pytest.param("gpu", marks=[pytest.mark.gpu, pytest.mark.skipif(not HAS_GPU, reason="no CUDA device")]),
]


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def load_case(name: str) -> dict[str, np.ndarray]:
    """One directory of tests/data/r as {array name: array}."""
    path = R_DATA / name
    if not path.is_dir():
        raise FileNotFoundError(f"{path} is missing: run `pixi run fixtures` in tests/oracle")
    return {f.stem: np.load(f) for f in path.glob("*.npy")}


def coef_error_in_se(coef, ref, se):
    """Largest |coef - ref| in units of the standard error.

    Both cuglm and the oracles stop on a relative change in deviance, which pins coefficients
    down to about 1e-5 SE at best, so coefficients are compared on this scale.
    """
    return float(np.nanmax(np.abs(coef - ref) / se))


def rel_error(x, ref, floor=1e-8):
    return float(np.nanmax(np.abs(x - ref) / (np.abs(ref) + floor)))
