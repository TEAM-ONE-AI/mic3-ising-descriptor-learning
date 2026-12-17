# Data

All cached synthetic inputs needed by the default notebook and replay runner are included; no download or GPU is necessary.

- `spin_cache/`: original seeded spin batches; 18 anchor batches contain 96 discovery and 120 separate confirmation images; the remaining batches support the five-grid experiment. Images are reconstructed using the original deterministic render settings. Ground-truth spins are not supplied to image-only discovery.
- `continuous/`: original independent training/test feature banks, each containing 1,000 cases; includes spins, renderer inputs, labels, features and per-image metadata.
- `five_grid/`: original calibration and test feature records (five strengths, 12 per strength per split).
- `../config/`: archived anchor setup, calibration and checkpoint metadata.

`manifest.json` records SHA-256 hashes, lengths, and historical relative paths where applicable, for retained scientific inputs, results, portable code and the regression test fixture. `uv run --locked python scripts/verify_results.py` validates the manifest before recomputing headline metrics. Archived paths referenced inside the original evidence are resolved by the portable wrappers or recreated temporarily; the numerical evidence has not been edited.

Use the optional `uv run --locked python scripts/reproduce.py fresh-bank` command to generate new inputs without changing these files.
