# Refactor handoff

This is a replacement source tree, not a clone or a remote commit. The current temporary session could not access GitHub editing or clone the repository. No branch or tag was created; no file on GitHub was changed. The original public repository should be backed up before applying this tree.

## Apply safely in a clean checkout

1. Fetch the remote, switch to `main`, and verify that the working tree is clean and up to date. Record `git rev-parse HEAD`. Confirm the branch/tag names below do not already exist.
2. Create the archive branch (`git branch legacy HEAD`) and annotated tag (`git tag -a pre-reference-refactor -m 'Before reference refactor' HEAD`). Push those two refs separately and confirm their SHAs match the original main commit. Do not force-push or overwrite existing refs.
3. Create `refactor/reference-implementation` from the preserved commit. Replace the old tracked files with this source tree (do not touch `.git`, personal local data or untracked work). Review the full diff, including removal of historical outputs, preprocessing utilities, stacking and experimental models. Retain any needed licensing notices or original source provenance.
4. Run Python and R tests, confirm metric naming/definitions against the chosen CCAO environment, approve the license, and review the remaining limitations below. Commit to the refactor branch and open a pull request. Merge only after review. Do not rewrite the original history.

## Verification and outstanding work

- Python objective derivative, parity, serialization, metrics, diagnostic, selection and temporal validation tests executed locally; see `tests/`.
- The synthetic example and CSV configuration runner executed, including full held-out and forward paths and figure export. No official CCAO data was downloaded or used.
- R is not installed in the execution environment, so the R test and actual lightsnip dispatch patch remain unexecuted. CI includes an R job; it has not run remotely.
- PyArrow was unavailable locally. The runner has a CSV output fallback and parquet support through pandas/pyarrow; real parquet I/O remains untested.
- Exact paper-specific metric/diagnostic edge conventions and original change-point event detector require the executed research scripts. The new implementations are explicit references, not a verified numerical reproduction. Small-sample VEI abstains rather than using an unverified grouping rule.
- The exact CCAO run's training extract, predictor list, hyperparameters, package versions and sale identifiers are needed for real-data reproduction. The thin adapter implements only two documented filters. No production runtime claim has been verified.
- No software license was chosen on behalf of the contributors. Confirm code provenance and compatible licensing before public release. Until then do not claim this tree is licensed for unrestricted redistribution.
