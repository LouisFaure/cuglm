# cuglm

Fit many generalized linear models on the GPU, one per feature, sharing one design matrix.
The typical case is one model per gene across cells or samples.

Status: early development. The current code is a dense float64 CuPy implementation, validated
against statsmodels and R. Sparse kernels, dispersion estimation and mixed precision come next.

## Families

| `family`     | Link     | Variance      | Dispersion                                      |
| ------------ | -------- | ------------- | ----------------------------------------------- |
| `"gaussian"` | identity | σ²            | estimated per feature from the residuals        |
| `"poisson"`  | log      | μ             | 1                                               |
| `"nb"`       | log      | μ + α μ²      | α per feature, fixed (`dispersion=`)             |

α is the overdispersion, the same as glmGamPoi's `overdispersion`, statsmodels' `alpha`, edgeR's
`dispersion` and DESeq2's dispersion. MASS's `theta` is 1/α.

## Usage

```python
import cuglm

res = cuglm.fit(Y, X, family="nb", dispersion=alpha, size_factors=sf)
res.coef        # (n_features, n_coef), natural log scale
res.se          # standard errors
res.deviance
res.wald(contrast)          # z, p-values
res.lrt(X_reduced)          # likelihood ratio test against a nested design
```

`Y` is observations × features (the AnnData orientation) and can be a NumPy, CuPy or SciPy/CuPy
sparse matrix. `X` is observations × coefficients.

## Install

```bash
uv sync --extra rapids-cu12
```

## Tests

```bash
uv run pytest
```

The reference values in `tests/data/r` come from R (glm, MASS, glmGamPoi, edgeR, DESeq2). R is
not needed to run the tests. To rebuild them, see `tests/oracle/README.md`.
