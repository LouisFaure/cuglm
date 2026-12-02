"""Array backend: NumPy on the host or CuPy on the GPU, with the same code path."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.special as np_special


def get_xp(device: str):
    if device == "cpu":
        return np
    if device == "gpu":
        try:
            import cupy as cp
        except ImportError as err:
            raise ImportError("device='gpu' needs CuPy: install cuglm[rapids-cu12]") from err
        return cp
    raise ValueError(f"device must be 'gpu' or 'cpu', got {device!r}")


def special(xp):
    if xp is np:
        return np_special
    import cupyx.scipy.special as cp_special

    return cp_special


def asarray(x, xp, dtype=np.float64):
    """Dense array on the backend's device."""
    if xp is np:
        if hasattr(x, "get"):
            x = x.get()
        return np.asarray(x, dtype=dtype)
    return xp.asarray(x, dtype=dtype)


def to_numpy(x):
    if x is None:
        return None
    return x.get() if hasattr(x, "get") else np.asarray(x)


def is_sparse(x) -> bool:
    if sp.issparse(x):
        return True
    try:
        import cupyx.scipy.sparse as cpsp
    except ImportError:
        return False
    return cpsp.issparse(x)


class FeatureMatrix:
    """Observations x features, dense or sparse, read one block of features at a time.

    Sparse input is converted once to CSC so a feature block is a contiguous column slice.
    """

    def __init__(self, Y, xp):
        self.xp = xp
        if is_sparse(Y):
            self._Y = Y.tocsc()
            self.sparse = True
        else:
            self._Y = Y
            self.sparse = False
        if self._Y.ndim != 2:
            raise ValueError(f"Y must be 2-D (observations x features), got shape {self._Y.shape}")
        self.shape = self._Y.shape

    def block(self, start: int, stop: int):
        """Columns start:stop as a dense float64 array on the device."""
        part = self._Y[:, start:stop]
        if self.sparse:
            part = part.toarray()
        return asarray(part, self.xp)


def feature_blocks(n_features: int, batch_size: int):
    for start in range(0, n_features, batch_size):
        yield start, min(start + batch_size, n_features)


def default_batch_size(n_obs: int, n_features: int, xp, n_arrays: int = 10) -> int:
    """Features per block so that about n_arrays (n_obs x block) float64 arrays fit in memory.

    On the GPU this uses a quarter of the free device memory; on the host a fixed 2 GiB.
    """
    if xp is np:
        budget = 2 * 1024**3
    else:
        free, _ = xp.cuda.runtime.memGetInfo()
        budget = free // 4
    per_feature = n_arrays * n_obs * 8
    return int(max(1, min(n_features, budget // per_feature)))
