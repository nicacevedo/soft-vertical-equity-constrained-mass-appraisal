# Reproducing the November 2026 paper

The objectives and principal tolerance-band and selection rules follow the paper. The reference is not a numerical replication of its tables or of the production CCAO pipeline.

`configs/paper.yaml` records the published positive penalty grid, cumulative window dates and known model settings. The CLI refuses to run this configuration until the original data, split membership and final manuscript conventions are verified. The practical workflow remains available with `params.yaml`.

## Research source and remaining checks

The [September submission tag](https://github.com/nicacevedo/soft-vertical-equity-constrained-mass-appraisal/tree/submission-candidate-20260910) contains the original [DeltaNL estimator](https://github.com/nicacevedo/soft-vertical-equity-constrained-mass-appraisal/blob/submission-candidate-20260910/utils/delta_nl.py), [screening module](https://github.com/nicacevedo/soft-vertical-equity-constrained-mass-appraisal/blob/submission-candidate-20260910/utils/rho_screening_v2.py) and [transition analysis](https://github.com/nicacevedo/soft-vertical-equity-constrained-mass-appraisal/blob/submission-candidate-20260910/utils/transition_regions.py). The reference now implements the identifier-based DeltaNL fold rule and the original regression solver. Verify against the tagged function with `python scripts/check_delta_nl_parity.py`. Confirm which screening script and stored paths produced the November tables, including any local unpushed changes.

- Verify original observation IDs, log-scale predictions, package versions and stored DeltaNL results (Appendix A.3).
- Identify the final descriptive screening script and verify its event rules, BIC, leave-one-fold-out results and original tests (Appendix E.5). Screening is not part of practical selection.
- Exact eligible data extract, predictor list, preprocessing, tuned hyperparameters, training order, seeds and original development/held-out/forward membership and fold IDs. Original row-level predictions and path tables, if redistributable, allow independent checks without retraining.

A fold manifest is a CSV or Parquet with `fold` (1 through K), `sale_id`, and `role` (`train` or `validation`), with unique sale IDs within each fold. Set `cv.split_manifest` to its path. Use `cv.strict_dates: false` only for the historical count-based protocol, with explicit original development and test extracts. The manifest fixes membership, not necessarily the historical within-day row order. Use the original row order and full configuration for a numerical reproduction. The practical default moves all sales on the boundary day to validation.

Published sample-size checks (Table 11):

| Fold | Train | Validation |
|---:|---:|---:|
| 1 | 46,888 | 5,209 |
| 2 | 100,776 | 11,197 |
| 3 | 151,187 | 16,798 |
| 4 | 200,908 | 22,323 |
| 5 | 252,486 | 28,053 |
| 6 | 298,022 | 33,113 |
| 7 | 310,147 | 34,460 |

Development: 344,607; held-out: 38,290; forward: 26,641. Check the original membership, not just these counts. The count convention is verified against Table 11; it floors the validation count before assigning the remainder to training.

Verify the historical ΔNL paths and the published tolerance bands (Direct 0.471–4.498, Surrogate 0.115–0.954), constrained choices (1.677, 0.409), Nash choices (2.223, 0.954) and descriptive regions (0.356–2.560, 0.202–2.223). Rounded published values are verification targets, never defaults. The historical VEI rank assignment for unequal groups is also unverified; `equal_count` preserves the initial reference convention provisionally, while practical evaluation uses R7 under the September 2026 IAAO standard.

## Verification and scaling

Run `python -m pytest -q`, `python examples/quick_start.py` and `Rscript R/test_objectives.R`. These check functionality, not empirical equivalence. R uses the existing CCAO scaling; Python uses Appendix D.2. The reference keeps stored predictions in memory: a full Cook County path can consume several GB. Use a moderate practical grid and measure resources; incremental Parquet storage and full-scale profiling remain outstanding. Bootstrap and leave-one-fold-out for affine condition on its original calibrated grid.

## Licensing

The repository currently has no approved reuse license. The CCAO-compatible mathematical formulas and API conventions are documented, but provenance and rights in any adapted source should be reviewed with contributors. CCAO's `lightsnip` publishes AGPL-3.0; do not assume copied source can be relicensed permissively. A permissive license such as MIT or BSD-3-Clause is a proposal for independently authored code only, subject to contributor approval and any third-party obligations. No license is granted by this note.
