# cuglm

Fit many generalized linear models on the GPU, one per feature, sharing one design matrix
(typically one model per gene or peak across cells or samples).

Status: early development. Everything runs in float64 and is validated against statsmodels and R.

## Families

| `family`     | Link             | Variance  | Dispersion                                        |
| ------------ | ---------------- | --------- | ------------------------------------------------- |
| `"gaussian"` | identity         | σ²        | estimated per feature from the residuals          |
| `"poisson"`  | log              | μ         | 1                                                 |
| `"nb"`       | log              | μ + α μ²  | α per feature, fixed or estimated (`dispersion=`) |
| `"binomial"` | logit or cloglog | μ (1 − μ) | 1; for a 0/1 response such as binarized peaks     |

α is the overdispersion (glmGamPoi's `overdispersion`, statsmodels' `alpha`, edgeR/DESeq2's
dispersion; MASS's `theta` is 1/α).

## Usage

```python
import cuglm

res = cuglm.fit(Y, X, family="nb", dispersion="glmgampoi", size_factors=sf)
res.coef                # (n_features, n_coef), natural log scale
res.se                  # standard errors
res.deviance
res.wald(contrast)      # stat, p-values
res.lrt(X_reduced)      # likelihood ratio test against a nested design
```

`Y` is observations × features (AnnData orientation; NumPy, CuPy, or SciPy/CuPy sparse).
`X` is observations × coefficients (include the intercept yourself). Pass `device="cpu"` to run
the same algorithm in NumPy.

### NB dispersion

`dispersion` is a fixed α (scalar or one per feature) or:

- `"glmgampoi"`: glmGamPoi's per-gene estimate (`overdispersion_shrinkage = FALSE`), Cox-Reid
  adjusted by default. Agrees with glmGamPoi within 1% except on very sparse genes (1–5 nonzero
  cells), where α is poorly identified.
- `"mle"`: joint MLE of α and the coefficients, as `MASS::glm.nb`, falling back to the Poisson
  fit (α = 0) when it has higher likelihood.

### Binarized peaks

```python
res = cuglm.fit(Y_binary, X, family="binomial")                                  # logit
res = cuglm.fit(Y_binary, X, family="binomial", link="cloglog", size_factors=sf)
```

With `link="cloglog"`, P(y = 1) = 1 − exp(−exp(η)) is the exact probability that a Poisson count
with log-mean η is nonzero, so `log(size_factors)` enters as an offset just as for counts.
Unlike R's `glm`, cuglm uses the exact unclipped Bernoulli likelihood.

A sparse 0/1 `Y` on the GPU uses a fused CUDA kernel that never densifies `Y` (requires a shared
offset and at most 12 coefficients; otherwise cuglm warns and falls back to dense blocks).

### Fit status and edge cases

`res.status` and `res.dispersion_status` report per-feature outcomes (see `cuglm.Status`).

- All-zero (or all-one, for binomial) features get NaN coefficients (`ALL_ZERO` / `ALL_ONE`) when
  the design has no finite MLE (e.g., includes an intercept).
- When a coefficient diverges (e.g., a group with no counts/1s, or separation), `deviance` and
  `lrt()` remain valid while Wald tests on the diverging term do not: the fit is either `SINGULAR`
  (NaN `cov`/`se` for unidentified terms only, keeping valid variances for the rest) or
  `CONVERGED`/`MAX_ITER` with a very large `se`.

## Install

```bash
uv sync --extra rapids-cu12
```

## Tests

```bash
uv run pytest
```

Reference values in `tests/data/r` come from R (`glm`, `MASS`, `glmGamPoi`, `edgeR`, `DESeq2`);
R is not needed to run the tests (see `tests/oracle/README.md` to rebuild them).

## Benchmark

GPU only. Simulates an ATAC-like sparse binary matrix on the GPU and fits it (on an RTX PRO 6000,
100,000 cells × 300,000 peaks at 3.6% density fits in 12 s for logit or 14 s for cloglog, plus
10–12 s for a single-coefficient LRT):

```bash
python -u benchmarks/binary_peaks.py --cells 100000 --peaks 300000 --lrt
```
