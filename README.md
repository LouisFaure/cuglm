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
- `"mle"`: the joint maximum likelihood of α and the coefficients, as `MASS::glm.nb`. Where the
  alternation between the two ends at a local maximum below the Poisson fit, cuglm returns the
  Poisson fit (α = 0), which MASS does not. The estimate does not depend on the scale of the
  size factors.

On genes with only 1 to 5 nonzero cells, `"glmgampoi"` can differ from glmGamPoi by more than
10×. The likelihood in α is nearly flat there, and glmGamPoi itself is erratic on such genes
(for example α = 39501 with a coefficient of −393). On genes with more counts, the two agree
to within 1%.

`res.dispersion_status` says how each α was found (`cuglm.Status`): `CONVERGED`, `ALPHA_ZERO`
(no overdispersion, α = 0), `NO_COX_REID` (the adjusted likelihood grows without bound, so α,
possibly 0, is estimated without the adjustment, as glmGamPoi does), `ALPHA_MAX`, `STALLED` or
`MAX_ITER`. When XᵀWX is singular, for example for a gene with no counts in one patient whose
coefficient runs to −∞, the Cox-Reid term is taken on the directions the data identify. That
is its limit as the coefficient diverges, the same as leaving those cells and that coefficient
out of the model.

`res.status` is `SINGULAR` for a fit that converged where the Fisher information is singular to
rounding. This happens when cells deep in a saturated tail leave a combination of coefficients
unidentified, for example a patient covariate for a gene with no counts in that patient, once
an offset or the fit has pushed those cells to means below about 1e-13 of the others. The
coefficients in that combination get NaN in `cov` and `se`, and so does any Wald test that uses
them. The other coefficients keep their variances, so a test of the program or condition of
interest stays valid. The deviance and `lrt()` stay valid as well, because the likelihood is
still maximised.

Without an offset, such a coefficient runs toward −∞ only until the deviance stops improving,
typically around −20 to −30 relative to the other patients, where some information is left. The
fit is then usually `CONVERGED`, not `SINGULAR`, and that coefficient has a huge `se` (10² to 10⁵)
instead of NaN. Treat it as unidentified. The other coefficients, their variances and α are the
same in both cases.

### Binarized peaks

```python
res = cuglm.fit(Y_binary, X, family="binomial")                                   # logit
res = cuglm.fit(Y_binary, X, family="binomial", link="cloglog", size_factors=sf)  # see below
```

With `link="cloglog"`, P(y = 1) = 1 − exp(−exp(η)): the probability that a Poisson count with
log-mean η is nonzero. If peaks are binarized counts, this is the exact model for them, and
log(size factors) enters as an offset just as for counts. Logit is R's default binomial link.

cuglm uses the exact Bernoulli likelihood, where R's `glm` clips p into [ε, 1 − ε]. The two agree
except for a cell deep in a saturated tail that the fit gets wrong, such as a 0 in a cell with a
very large size factor under cloglog. There the clipped likelihood is flat while the score is
not, and R can stop at a wrong fit; cuglm finds the MLE. The deviance of such a cell is its exact
value, not R's −2 log ε = 72.1.

A sparse `Y` on the GPU (SciPy or CuPy, any 0/1 dtype) goes through a fused CUDA kernel that
never densifies `Y`. For each peak, it marks the peak's nonzero cells in a bitmap in shared
memory, then makes one pass over all cells. On an RTX PRO 6000 (Blackwell), 100,000 cells ×
300,000 peaks at 3.6% density (1.1e9 nonzeros) fits in 12 s (logit) or 14 s (cloglog), and the
likelihood ratio test for one coefficient takes another 10 to 12 s (`benchmarks/binary_peaks.py`).
The kernel needs one offset shared by all peaks and at most 12 coefficients; otherwise cuglm
warns and falls back to dense blocks.

Peaks that are all 0 or all 1 get NaN coefficients (status `ALL_ZERO` / `ALL_ONE`), when the
design can send every η to ±∞ (it can whenever it has an intercept). When a group has no 1s at
all, or the 1s are separated along a covariate (both common in sparse data), a coefficient
diverges, as in R. The deviance and the LRT stay usable; the Wald test does not. Under complete
separation the fit may stop at `max_iter` (status `MAX_ITER`) as the deviance creeps toward 0.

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

## Benchmark

GPU only. It simulates an ATAC-like binary matrix on the GPU and fits it:

```bash
python -u benchmarks/binary_peaks.py --cells 100000 --peaks 300000 --lrt
```
