# cuglm

Fit many generalized linear models on the GPU, one per feature, sharing one design matrix.
The typical case is one model per gene across cells or samples.

Status: early development. Everything runs in float64 and is validated against statsmodels and R.

## Families

| `family`     | Link     | Variance      | Dispersion                                      |
| ------------ | -------- | ------------- | ----------------------------------------------- |
| `"gaussian"` | identity | σ²            | estimated per feature from the residuals        |
| `"poisson"`  | log      | μ             | 1                                               |
| `"nb"`       | log      | μ + α μ²      | α per feature, fixed or estimated (`dispersion=`) |
| `"binomial"` | logit or cloglog | μ (1 − μ) | 1; for a 0/1 response such as binarized peaks |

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

### NB dispersion

`dispersion` is a fixed α (scalar or one per feature) or one of:

- `"glmgampoi"`: glmGamPoi's per-gene estimate (`glm_gp(overdispersion_shrinkage = FALSE)`),
  Cox-Reid adjusted by default.
- `"mle"`: the joint maximum likelihood of α and the coefficients, as `MASS::glm.nb`.

### Binarized peaks

```python
res = cuglm.fit(Y_binary, X, family="binomial")                                   # logit
res = cuglm.fit(Y_binary, X, family="binomial", link="cloglog", size_factors=sf)  # see below
```

With `link="cloglog"`, P(y = 1) = 1 − exp(−exp(η)): the probability that a Poisson count with
log-mean η is nonzero. If peaks are binarized counts, this is the exact model for them, and
log(size factors) enters as an offset just as for counts. Logit is R's default binomial link.

A sparse `Y` on the GPU goes through a fused CUDA kernel that never densifies `Y`. For each peak,
one pass over all cells handles y = 0, and a second pass over the peak's nonzero cells adds the
y = 1 terms. On an RTX PRO 6000 (Blackwell), 100,000 cells × 300,000 peaks at 3.6% density
(1.1e9 nonzeros) fits in about 12 s, and the likelihood ratio test for one coefficient takes
another 7 s (`benchmarks/binary_peaks.py`).

Peaks that are all 0 or all 1 get NaN coefficients (status `ALL_ZERO` / `ALL_ONE`). When a
group has no 1s at all (common in sparse data), that group's coefficient diverges, as in R. The
deviance and the LRT are still valid, but the Wald test is not.

## Install

```bash
uv sync --extra rapids-cu12
```

## Tests

```bash
uv run pytest
```

The reference values in `tests/data/r` come from R (glm, MASS, glmGamPoi, edgeR, DESeq2). R is
not needed to run the tests.

```bash
python -u benchmarks/binary_peaks.py --cells 100000 --peaks 300000 --lrt   # GPU only
``` To rebuild them, see `tests/oracle/README.md`.
