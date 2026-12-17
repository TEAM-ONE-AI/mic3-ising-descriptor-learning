# Release validation

The final submission excludes branding/LaTeX assets, duplicate figures, superseded runs and development records. The report PDF is retained. The standalone comparator reimplements the challenge's dihedral four-neighbour codebook without redistributing the organizer notebook.

- The retained scientific files and portable code pass SHA-256 verification.
- `uv run --locked python scripts/reproduce.py all` succeeds: 216 anchor images are reconstructed and the discovery algorithm learns the single group (7, 11); all seven locked predictors refit and reproduce all 1,000 independent test predictions (maximum absolute difference 2.59e-14).
- The original 15-case all-pair audit is aggregated from its final complete per-case evidence (15/15 exact support; 14/15 exact grouping). Its historical generator is not available; the campaign was not rerun.
- The five-grid cached analysis reproduces all point metrics; historical timing medians are recomputed from all 300 original samples per method.
- The portable comparator matches the archived feature vectors on five held-out continuous images exactly and on all 60 held-out discrete images within the 1e-8 tolerance. The optional one-repeat fresh timing run passes the parity gate and reproduces all discrete predictions (300 new timing measurements across five methods; these are not the historical timing claim).
- The optional fresh one-image simulation/feature-bank smoke test completes without registration failures. The full fresh simulation banks were not regenerated.
- Ten package unit tests pass; the original duplicate kernel used for reference tests was replaced by a compact numerical reference fixture.
- All ten notebook code cells executed in a persistent IPython session (16.93 seconds), with populated plots and outputs. A standalone Jupyter-kernel run is not claimed because the sandbox blocks kernel sockets.
- The report PDF is two pages; the overview is generated from saved metrics.

## Team-layout release

The project was migrated to the shared Team One structure. The installable source package uses the src layout, the tests and scripts have their own directories, and the notebook lives under notebooks/. The original scientific arrays and stored results retained identical hashes after relocation.

- Actual uv lock generation resolved 106 packages, and uv sync --locked --group notebook installed the locked environment (Python 3.12, dependency versions as specified).
- uv lock --check passed.
- All 79 curated file hashes, the complete cached replay, and ten unit tests passed in that environment.
- All ten notebook cells executed sequentially in locked IPython from the notebooks/ directory in 17.2 seconds, with all outputs populated. A separate Jupyter kernel was attempted but could not start because this sandbox blocks socket operations.
- A fresh one-image simulation had zero registration failures; a fresh 60-image, one-repeat timing run passed every feature and prediction parity gate (300 measurements total). Historical latency remains the original measured result, not a hardware-independent claim.
