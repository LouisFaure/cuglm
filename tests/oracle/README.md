# R reference data

`make_fixtures.R` simulates the test data and fits it with R tools. It writes the results to
`../data/r/<case>/<name>.npy`, and those files are committed, so the tests don't need R.

To rebuild them:

```bash
cd tests/oracle
pixi run fixtures
```

`pixi.lock` pins R and the package versions; `../data/r/VERSIONS.txt` records what was used.

| Case                     | Tool                                   | Used by                      |
| ------------------------ | -------------------------------------- | ---------------------------- |
| `counts`                 | simulated NB counts, design, sf, alpha | all count tests              |
| `gaussian_glm`           | `stats::glm(gaussian)`                 | `test_vs_r.py`               |
| `poisson_glm`            | `stats::glm(poisson)`                  | `test_vs_r.py`               |
| `nb_fixed_mass`          | `glm(MASS::negative.binomial(theta))`  | `test_vs_r.py`               |
| `nb_fixed_glmgampoi`     | `glm_gp(overdispersion = alpha)`       | `test_vs_r.py`               |
| `nb_fixed_edger`         | `glmFit`, `glmLRT`                     | `test_vs_r.py`               |
| `nb_fixed_deseq2`        | `nbinomWaldTest` with fixed dispersions | `test_vs_r.py`              |
| `nb_mle_mass`            | `MASS::glm.nb`                         | `test_dispersion.py`         |
| `nb_mle_glmgampoi_cr`    | `glm_gp`, Cox-Reid adjusted            | `test_dispersion.py`         |
| `nb_mle_glmgampoi_nocr`  | `glm_gp`, no Cox-Reid adjustment       | `test_dispersion.py`         |
| `nb_shrunk_glmgampoi`    | `glm_gp` with shrinkage, `test_de`     | later                        |
| `binary`                 | simulated 0/1 peaks (cloglog model)    | `test_binomial.py`           |
| `binomial_logit`         | `stats::glm(binomial)`                 | `test_binomial.py`           |
| `binomial_cloglog`       | `stats::glm(binomial("cloglog"))`, offset log sf | `test_binomial.py` |

Conventions:

- alpha is the NB overdispersion, Var = μ + αμ². MASS's theta is 1/α.
- DESeq2 coefficients are log2 and are saved as log2. DESeq2's `deviance` column is
  −2 log-likelihood, saved as `minus2loglik`.
- R's glm uses `epsilon = 1e-12`, so the reference is converged well past cuglm's default.
- Genes 0, 1 and 2 are edge cases: all zero, zero in the whole group-1 arm (the group coefficient
  diverges), and very low counts.
- Binary peaks 0 to 3 are edge cases: all zero, all one, zero in the whole group-1 arm, a single 1.
- New cases go at the end of `make_fixtures.R` so earlier cases keep their random draws.
