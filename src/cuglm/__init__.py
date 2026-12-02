"""Fit many generalized linear models on the GPU."""

from ._fit import fit
from ._result import GLMResult, Status

__all__ = ["GLMResult", "Status", "fit"]
