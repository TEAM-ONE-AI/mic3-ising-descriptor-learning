# Learning symmetry-aware atomic descriptors

**Microscopy Hackathon 3 · Challenge 2.6 · Team One**

Discover which local interactions matter in synthetic microscopy images and which can be pooled into one descriptor, without supplying the active interactions or their symmetry in advance.

[Read the two-page report](reports/report.pdf) · [Open the reproducibility notebook](notebooks/reproduce.ipynb)

## Main results

In the anchor experiment, the image-only discovery algorithm selects two of 12 candidate offsets (horizontal and vertical nearest neighbours, classes 7 and 11) and groups them into a single soft unlike-pair descriptor. On a continuous signed-strength benchmark, the learned and physics-selected pair representations give identical predictions on 1,000 independent test images.

| Representation | Continuous test MAE ↓ | R² ↑ |
|---|---:|---:|
| **Learned pair** | **0.04555** | **0.99026** |
| Physics pair (preselected) | 0.04555 | 0.99026 |
| Physics codebook (observed) | 0.04821 | 0.98908 |
| All 12 candidate pairs | 0.04985 | 0.98829 |
| Pooled visual k-means | 0.12129 | 0.92257 |

![Independent test predictions, training-only learning curve and separate timing comparison](reports/results/overview.png)

The calibration uses 250 training rows from a 1,000-image training bank; the 1,000 test images are independent. The saved five-family audit gives 15/15 exact support and 14/15 exact grouping at 480 confirmation images per case. In the separate five-grid timing study, the median frozen raw-to-prediction latency is 10.60 ms on the original CPU. These are synthetic data results, not experimental microscopy validation.

## Repository layout

```text
config/                       Frozen benchmark setup and experiment protocols
data/                         Synthetic spin caches, feature banks, SHA-256 manifest
docs/                         Result guide, validation and original environment
notebooks/
  reproduce.ipynb             Interactive reproduction and result audit
reports/
  report.pdf                  Final two-page report
  results/                    Numerical evidence and research figures
scripts/
  reproduce.py                Experiment runner
  verify_results.py           Integrity and result audit
  plot_results.py              Regenerate overview figure
src/ising_descriptors/         Installable image-first API and experiment code
tests/                        Deterministic unit tests and numerical fixture
pyproject.toml                 Project and dependency declarations
uv.lock                        Resolved dependency versions and wheel hashes
```

Only final scientific inputs, methods and supporting results are included. Scientific arrays and saved numerical results retain their original bytes; obsolete development records, duplicate figures, organizer notebook and branding/LaTeX assets are omitted. The discrete-analysis wrapper reconstructs its expected historical paths in a temporary directory, and the physics-codebook definition is implemented in a standalone comparator.

## Start here: Jupyter notebook

From the repository root, use Python 3.12 and uv:

```bash
uv sync --locked --group notebook
uv run --locked --group notebook jupyter lab notebooks/reproduce.ipynb
```

Open [reproduce.ipynb](notebooks/reproduce.ipynb), choose the environment kernel and select **Run All**. The populated notebook describes the method, reconstructs the original 96 discovery and 120 independent confirmation images, actually relearns the anchor offsets from image intensities, reproduces the continuous model refit and prediction results, and audits the stored validation and timing evidence. No external download, GPU or fresh large simulation is required.

## Quick audit and experiment runner

```bash
uv sync --locked
uv run --locked python scripts/verify_results.py
uv run --locked python scripts/reproduce.py all
uv run --locked python scripts/plot_results.py
```

| Command | What it runs |
|---|---|
| `uv run --locked python scripts/reproduce.py verify` | Input SHA-256, continuous scores, support counts and timing medians |
| `uv run --locked python scripts/reproduce.py discovery` | Image reconstruction and actual anchor support and equivalence discovery |
| `uv run --locked python scripts/reproduce.py image` | One independent raw image through the frozen descriptor |
| `uv run --locked python scripts/reproduce.py continuous` | Refit locked models on 250 rows and predict 1,000 independent rows |
| `uv run --locked python scripts/reproduce.py five-grid` | Original cached discrete benchmark analysis in a temporary directory |
| `uv run --locked python scripts/reproduce.py tests` | Ten package unit tests |
| `uv run --locked python scripts/plot_results.py` | README overview from archived numerical results |

The runner recomputes headline results using the original cached inputs, without loading serialized estimators. The all-pair audit is reproduced at the per-case decision level, not rerun from its original generator (not present in the recovered archives). Historical timing observations are aggregated, not claimed to be new timings. To benchmark the same frozen pipeline on your CPU, run `uv run --locked python scripts/reproduce.py timing --output-dir reproduced_timing` (five repeats by default; use `--repeats 1` for a smoke run).

## Reproduce simulation inputs (optional)

All input banks are bundled; see [the data guide](data/README.md) and [input manifest](data/manifest.json). For a new Monte Carlo + image descriptor bank, run the original signed-strength simulator with a fresh output directory:

```bash
# Small smoke test, not the full original seeded campaign
uv run --locked python scripts/reproduce.py fresh-bank --split train --count 2 --output-dir fresh_train_smoke
# Full train/test bank generation (can be expensive)
uv run --locked python scripts/reproduce.py fresh-bank --split train --output-dir fresh_train
uv run --locked python scripts/reproduce.py fresh-bank --split test --output-dir fresh_test
```

This optional stage recreates the feature banks with the original frozen representation and original seeded protocol; it does not rerun the original model-selection campaign or replace archived results. Small smoke runs use a shortened RNG draw sequence. Full fresh banks were not generated during submission packaging. Original Python/library versions are documented in `docs/environment-original.txt`; it lists recorded direct dependencies, not a fully transitive freeze. Numerical identity across hardware and library versions is not guaranteed.

## Methods and evaluation

**Image-first discovery.** Synthetic spin configurations render as STM-like images with variation in lattice pitch, image phase and noise. FFT-based registration and an intensity-axis/Gaussian-mixture procedure estimate soft site probabilities. Conditional-swap logistic coefficients are estimated for all 12 undirected pair classes. Simultaneous confidence intervals establish consistent nonzero support in independent discovery and confirmation samples. The practical equivalence margin is 0.06, and complete-link grouping requires all within-group pairs to meet the interval criterion.

**Descriptor and supervised calibration.** For each learned group, the descriptor averages posterior unlike-pair probabilities across the periodic lattice. It is invariant to global binary-label reversal; the anchor pools horizontal and vertical neighbours. Polynomial ridge and k-NN calibration candidates are chosen using training-only nested cross-validation. A fixed paired-bootstrap stopping rule selects 250 training cases; the final independent bank is not used in model or budget selection.

**Comparators.** The physics pair specifies the nearest-neighbour group in advance, the all-pair baseline retains 12 separate features, and the pooled visual baseline uses training-only patch k-means. The physics codebook uses observed states; the exact-spin oracle is privileged, not image-only. Pooled k-means is not an exact reproduction of the supplied notebook's pycroscopy.ImageWindowing workflow.

**Scope.** The pairwise feature family and candidate offsets are predefined. The method learns support and grouping, not arbitrary descriptor forms. The signed-strength experiment uses the frozen anchor rather than rediscovery across signed strengths. Fixed composition, finite sweeps, periodic square lattices, and axis-aligned registration limit generalization. Timing excludes discovery, fitting, image rendering and disk I/O. No experimental microscopy transfer or Notebook 2 spatiotemporal PFM benchmark is claimed.

## Validation and release

See [docs/results.md](docs/results.md) for what each result file supports and [docs/validation.md](docs/validation.md) for release verification. The report PDF is included; its editable Overleaf source is a separate submission. No branding assets, fonts, or organizer notebook are distributed in this repository. No public remote has been created.
