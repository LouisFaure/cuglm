"""Array backend: NumPy on the host or CuPy on the GPU, with the same code path."""

from __future__ import annotations

import contextlib
import sys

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
    # A CuPy sparse matrix can only exist if cupyx.scipy.sparse is already imported; checking
    # first keeps device="cpu" from importing CuPy.
    if "cupyx.scipy.sparse" not in sys.modules:
        return False
    return sys.modules["cupyx.scipy.sparse"].issparse(x)


def solve(A, B, xp):
    """Batched solve of A X = B. A singular system gives NaN in its row of the batch.

    NumPy raises for the whole batch if any matrix is singular; this falls back to one solve
    per matrix so the other features keep their results. CuPy does not raise; a singular
    factorisation yields non-finite values, which callers check.
    """
    if xp is not np:
        return xp.linalg.solve(A, B)
    try:
        return np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        out = np.full(np.broadcast_shapes(A.shape[:-1] + (1,), B.shape), np.nan)
        for g in range(A.shape[0]):
            with contextlib.suppress(np.linalg.LinAlgError):
                out[g] = np.linalg.solve(A[g], B[g])
        return out


def inv(A, xp):
    """Batched inverse; singular matrices give NaN (see solve)."""
    if xp is not np:
        return xp.linalg.inv(A)
    return solve(A, np.broadcast_to(np.eye(A.shape[-1]), A.shape), np)


def can_diverge(X) -> bool:
    """Whether some direction v has X v < 0 in every row, so eta -> -inf everywhere.

    Only then does an all-zero response (or, with -v, an all-one binomial response) have its
    likelihood supremum at infinity. Without such a direction, for instance a design with no
    intercept whose column changes sign, the MLE is finite and the feature is fitted.
    """
    if (np.all(X > 0, axis=0) | np.all(X < 0, axis=0)).any():
        return True
    if not np.abs(X).sum(axis=1).all():  # an all-zero row has X v = 0 for every v
        return False
    from scipy.optimize import linprog

    # Scaling columns and then rows changes no sign of X v (v rescales with the columns), and
    # keeps HiGHS from treating small entries as zero. Its answer is then checked.
    Xs = X / np.abs(X).max(axis=0)
    Xs = Xs / np.abs(Xs).max(axis=1, keepdims=True)
    res = linprog(np.zeros(X.shape[1]), A_ub=Xs, b_ub=-np.ones(X.shape[0]), bounds=(None, None), method="highs")
    return res.status == 0 and bool((Xs @ res.x < 0).all())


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
