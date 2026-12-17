import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import hashlib
import json
import pathlib
import time
import numpy as np
from sklearn.covariance import LedoitWolf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path.cwd()
OUT = ROOT / "ising_solution"
BANKS = OUT / "nn_banks"
FINAL = OUT / "final_benchmark"
FINAL.mkdir(parents=True, exist_ok=True)
GRID = np.asarray([0.00, 0.15, 0.30, 0.45, 0.60], dtype=float)
N_PER_SPLIT = 12
BOOT = 500
SEED = 20261216
HIST_METHODS = {"physics_codebook_observed", "physics_codebook_exact", "pooled_kmeans12"}
METHOD_LABELS = {
    "learned_pair": "Learned pair group",
    "all_pair": "All 12 pair offsets",
    "physics_pair_observed": "Physics pair (image)",
    "physics_pair_exact": "Physics pair (exact-spin oracle)",
    "physics_codebook_observed": "Physics codebook (image)",
    "physics_codebook_exact": "Physics codebook (exact-spin oracle)",
    "pooled_kmeans12": "Pooled visual k-means",
}
METHODS = list(METHOD_LABELS)
t0 = time.perf_counter()

def sha256(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))

def bhattacharyya_angle(a, b):
    a = np.clip(np.asarray(a, dtype=float), 0.0, None)
    b = np.clip(np.asarray(b, dtype=float), 0.0, None)
    coefficient = np.sum(np.sqrt(a * b), axis=-1)
    return np.arccos(np.clip(coefficient, 0.0, 1.0))

def distance_matrix(calibration, targets, method):
    """Fit class means on calibration; use Bhattacharyya for histograms,
    pooled within-class Ledoit-Wolf Mahalanobis for pair-moment vectors."""
    means = calibration.mean(axis=1)
    if method in HIST_METHODS:
        return bhattacharyya_angle(targets[:, None, :], means[None, :, :])
    residuals = np.concatenate(
        [calibration[k] - means[k] for k in range(len(GRID))], axis=0
    )
    cov = LedoitWolf().fit(residuals).covariance_
    d = cov.shape[0]
    scale = max(float(np.trace(cov)) / max(d, 1), 1e-12)
    cov = cov + np.eye(d) * scale * 1e-8
    precision = np.linalg.pinv(cov, hermitian=True)
    delta = targets[:, None, :] - means[None, :, :]
    d2 = np.einsum("nki,ij,nkj->nk", delta, precision, delta, optimize=True)
    return np.sqrt(np.maximum(d2, 0.0))

def metrics_from(calibration, test, method):
    test_rows = np.concatenate([test[k] for k in range(len(GRID))], axis=0)
    truth_idx = np.repeat(np.arange(len(GRID)), N_PER_SPLIT)
    dist = distance_matrix(calibration, test_rows, method)
    pred_idx = np.argmin(dist, axis=1)
    error = (pred_idx - truth_idx) * 0.15
    confusion = np.zeros((len(GRID), len(GRID)), dtype=int)
    np.add.at(confusion, (truth_idx, pred_idx), 1)
    per_class = []
    for k, w in enumerate(GRID):
        mask = truth_idx == k
        per_class.append({
            "true_w": float(w),
            "n": int(mask.sum()),
            "accuracy": float(np.mean(pred_idx[mask] == k)),
            "mean_estimated_w": float(GRID[pred_idx[mask]].mean()),
            "mae_w": float(np.mean(np.abs(error[mask]))),
        })
    return {
        "accuracy": float(np.mean(pred_idx == truth_idx)),
        "mae_w": float(np.mean(np.abs(error))),
        "rmse_w": float(np.sqrt(np.mean(error ** 2))),
        "bias_w": float(np.mean(error)),
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
        "predicted_w": GRID[pred_idx].tolist(),
        "true_w": GRID[truth_idx].tolist(),
        "distance_matrix": dist.tolist(),
    }

def bootstrap_metrics(calibration, test, method, seed):
    rng = np.random.default_rng(seed)
    vals = np.empty((BOOT, 4), dtype=float)
    nclass, ncal, _ = calibration.shape
    for b in range(BOOT):
        cb = np.stack([
            calibration[k, rng.integers(0, ncal, size=ncal)]
            for k in range(nclass)
        ])
        tb = np.stack([
            test[k, rng.integers(0, test.shape[1], size=test.shape[1])]
            for k in range(nclass)
        ])
        rows = np.concatenate([tb[k] for k in range(nclass)], axis=0)
        truth = np.repeat(np.arange(nclass), test.shape[1])
        pred = np.argmin(distance_matrix(cb, rows, method), axis=1)
        err = (pred - truth) * 0.15
        vals[b] = (
            np.mean(pred == truth),
            np.mean(np.abs(err)),
            np.sqrt(np.mean(err ** 2)),
            np.mean(err),
        )
    return {
        name: [float(x) for x in np.quantile(vals[:, i], [0.025, 0.975])]
        for i, name in enumerate(("accuracy", "mae_w", "rmse_w", "bias_w"))
    }

# Validate and load the five already completed calibration/test banks.
banks = []
bank_provenance = []
all_seeds = []
for i, w in enumerate(GRID):
    path = BANKS / f"class_{i}_w{w:.2f}.json"
    if not path.is_file():
        raise FileNotFoundError(f"required completed bank missing: {path}")
    obj = read_json(path)
    if obj.get("status") != "complete" or obj.get("class_index") != i or obj.get("w") != float(w):
        raise RuntimeError(f"bank identity/status mismatch: {path.name}")
    records = obj.get("records", [])
    if len(records) != 2 * N_PER_SPLIT:
        raise RuntimeError(f"{path.name}: expected 24 records, got {len(records)}")
    split_records = {}
    for split in ("calibration", "test"):
        rr = [r for r in records if r.get("split") == split]
        if len(rr) != N_PER_SPLIT:
            raise RuntimeError(f"{path.name}: {split} count is {len(rr)}")
        rr = sorted(rr, key=lambda r: int(r["seed"]))
        split_records[split] = rr
        all_seeds.extend(int(r["seed"]) for r in rr)
    for r in records:
        if set(r.get("features", {})) != set(METHODS):
            raise RuntimeError(f"{path.name}: feature schema mismatch at seed {r.get('seed')}")
        if not np.isfinite(float(r["segmentation_accuracy_evaluation_only"])):
            raise RuntimeError(f"{path.name}: invalid segmentation metric")
    banks.append((obj, split_records))
    bank_provenance.append({
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": sha256(path),
        "elapsed_seconds": float(obj.get("elapsed_seconds", 0.0)),
        "simulations_run_total": int(obj.get("simulations_run_total", 0)),
        "simulations_run_this_invocation": int(obj.get("simulations_run_this_invocation", 0)),
        "cache_batches": obj.get("cache_reports", []),
        "records": len(records),
    })
if len(all_seeds) != len(set(all_seeds)):
    raise RuntimeError("seed overlap across calibration/test or parameter classes")

calibration = {}
test = {}
feature_meta = {}
for method in METHODS:
    cal = []
    tst = []
    for _, splits in banks:
        cal.append(np.asarray([r["features"][method] for r in splits["calibration"]], dtype=float))
        tst.append(np.asarray([r["features"][method] for r in splits["test"]], dtype=float))
    cal = np.stack(cal)
    tst = np.stack(tst)
    if cal.ndim != 3 or tst.shape != cal.shape or not np.isfinite(cal).all() or not np.isfinite(tst).all():
        raise RuntimeError(f"invalid descriptor array for {method}: {cal.shape}, {tst.shape}")
    if method in HIST_METHODS:
        if np.any(cal < -1e-9) or np.any(tst < -1e-9):
            raise RuntimeError(f"negative histogram entries in {method}")
        if not np.allclose(cal.sum(axis=2), 1.0, atol=1e-6) or not np.allclose(tst.sum(axis=2), 1.0, atol=1e-6):
            raise RuntimeError(f"histogram normalization failed for {method}")
    calibration[method] = cal
    test[method] = tst
    feature_meta[method] = {
        "dimension": int(cal.shape[2]),
        "distance": "Bhattacharyya angle arccos(sum(sqrt(p*q)))" if method in HIST_METHODS else "pooled within-class Ledoit-Wolf Mahalanobis",
        "histogram_normalized": method in HIST_METHODS,
    }

# Test-only metrics and two-stage (calibration + test) stratified image bootstrap.
results = {}
for j, method in enumerate(METHODS):
    point = metrics_from(calibration[method], test[method], method)
    ci = bootstrap_metrics(calibration[method], test[method], method, SEED + j)
    results[method] = {
        "label": METHOD_LABELS[method],
        "point_estimates": {k: v for k, v in point.items() if k not in ("predicted_w", "true_w", "distance_matrix")},
        "bootstrap_95_percentile_ci": ci,
        "feature_metadata": feature_meta[method],
        "calibration_class_means": calibration[method].mean(axis=1).tolist(),
        "predicted_w": point["predicted_w"],
        "true_w": point["true_w"],
        "distance_matrix": point["distance_matrix"],
    }

# Calibration-only adjacent-class separations.
separations = {}
for method in METHODS:
    means = calibration[method].mean(axis=1)
    if method in HIST_METHODS:
        mat = bhattacharyya_angle(means[:, None, :], means[None, :, :])
    else:
        residuals = np.concatenate([
            calibration[method][k] - means[k] for k in range(len(GRID))
        ], axis=0)
        cov = LedoitWolf().fit(residuals).covariance_
        d = cov.shape[0]
        scale = max(float(np.trace(cov)) / max(d, 1), 1e-12)
        precision = np.linalg.pinv(cov + np.eye(d) * scale * 1e-8, hermitian=True)
        delta = means[:, None, :] - means[None, :, :]
        mat = np.sqrt(np.maximum(
            np.einsum("ijk,kl,ijl->ij", delta, precision, delta, optimize=True), 0.0
        ))
    separations[method] = {
        "matrix": np.asarray(mat).tolist(),
        "adjacent_grid_separations": [float(mat[i, i+1]) for i in range(len(GRID)-1)],
        "minimum_adjacent_separation": float(np.min([mat[i, i+1] for i in range(len(GRID)-1)])),
    }

# Evaluation-only image segmentation quality.
segmentation = {}
for i, w in enumerate(GRID):
    vals = [
        float(r["segmentation_accuracy_evaluation_only"])
        for r in banks[i][0]["records"]
    ]
    segmentation[str(float(w))] = {
        "n": len(vals), "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)),
        "min": float(np.min(vals)), "max": float(np.max(vals)),
    }

setup_path = OUT / "benchmark_nn_setup_v1.json"
setup = read_json(setup_path)
validation_path = OUT / "simulator_validation.json"
validation = read_json(validation_path)
audit_path = ROOT / "results" / "all_pair_equivalence_audit.json"
audit = read_json(audit_path) if audit_path.is_file() else None

def selected_diagnostics(obj, terms=("equil", "energy", "speed", "error", "exact", "partition", "support", "status", "outcome", "case")):
    found = {}
    def walk(x, prefix=""):
        if isinstance(x, dict):
            for k, v in x.items():
                key = f"{prefix}.{k}" if prefix else str(k)
                if any(t in str(k).lower() for t in terms):
                    if isinstance(v, (str, int, float, bool)) or v is None:
                        found[key] = v
                    elif isinstance(v, list) and len(v) <= 40:
                        found[key] = v
                if isinstance(v, (dict, list)):
                    walk(v, key)
        elif isinstance(x, list):
            for i, v in enumerate(x):
                if isinstance(v, (dict, list)):
                    walk(v, f"{prefix}[{i}]")
    walk(obj)
    return found

audit_summary = None
if audit is not None:
    audit_summary = {
        "path": str(audit_path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": sha256(audit_path),
        "top_level_keys": sorted(audit.keys()) if isinstance(audit, dict) else [],
        "selected_diagnostics": selected_diagnostics(audit),
        "interpretation": "Read-only inspection only; do not treat a partial or unresolved audit as a successful equivalence result.",
    }

setup_summary = {
    "discovery_source": setup.get("discovery_source"),
    "groups": setup.get("groups"),
    "discovery_summary": setup.get("discovery_summary"),
    "distance_validation": setup.get("distance_validation"),
    "cache_validation": setup.get("cache_validation"),
    "source_hashes": setup.get("source_hashes"),
}
validation_summary = {
    "sha256": sha256(validation_path),
    "top_level_keys": sorted(validation.keys()) if isinstance(validation, dict) else [],
    "validation_passed": validation.get("validation_passed") if isinstance(validation, dict) else None,
    "selected_diagnostics": selected_diagnostics(validation),
    "full_validation_record": validation,
}

total_new = sum(x["simulations_run_total"] for x in bank_provenance)
total_bank_elapsed = sum(x["elapsed_seconds"] for x in bank_provenance)
result = {
    "schema_version": 1,
    "study": "Five-condition held-out descriptor discrimination benchmark",
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "settings": {
        "grid_w_kBT": GRID.tolist(),
        "calibration_per_class": N_PER_SPLIT,
        "test_per_class": N_PER_SPLIT,
        "total_calibration_images": int(len(GRID) * N_PER_SPLIT),
        "total_test_images": int(len(GRID) * N_PER_SPLIT),
        "bootstrap_replicates": BOOT,
        "bootstrap": "Stratified image-level resampling of both calibration and test banks; conditional on the fixed discovery representation/codebook.",
        "prediction": "Nearest of the five predeclared calibration grid values; this is discrete-grid discrimination, not continuous extrapolation.",
        "simulation_sweeps": 150,
        "composition": 0.45,
        "pitch_pixels_per_cell": [6, 7, 8],
        "render_noise": [0.12, 0.17],
    },
    "method_definitions": {
        "learned_pair": "Pair-moment descriptor pooled over the independently discovered offset group(s); discovery used images without simulation parameter labels.",
        "all_pair": "Unpooled vector of all 12 candidate undirected pair-offset moments.",
        "physics_pair_observed": "Nearest-neighbour pair moment from image-derived soft spin posteriors, using the known physical support as an oracle.",
        "physics_pair_exact": "Nearest-neighbour pair moment from exact spins; privileged evaluation-only oracle.",
        "physics_codebook_observed": "Notebook's 12-bin square-lattice physics codebook from thresholded image-derived posterior spins.",
        "physics_codebook_exact": "Same physics codebook from exact spins; privileged evaluation-only oracle.",
        "pooled_kmeans12": "12-cluster local image-patch codebook pooled over the unlabeled discovery images.",
    },
    "results": results,
    "calibration_only_adjacent_class_separation": separations,
    "evaluation_only_segmentation_quality": segmentation,
    "bank_provenance": bank_provenance,
    "unique_seed_count": len(set(all_seeds)),
    "simulation_efficiency": {
        "new_simulations_across_five_banks": int(total_new),
        "bank_elapsed_seconds_sum": float(total_bank_elapsed),
        "no_simulations_run_by_this_analysis_job": True,
    },
    "discovery_setup": setup_summary,
    "simulator_validation": validation_summary,
    "all_pair_equivalence_audit": audit_summary,
    "limitations": [
        "Synthetic fixed-composition binary periodic square lattices; 3x3 candidate window, pairwise interactions, axis-aligned registration, binary image emission and periodic boundaries remain structural priors.",
        "The learned pair grouping is data-discovered from unlabeled images, but the numerical inverse estimate uses labelled calibration simulations.",
        "The physics-pair and physics-codebook observed methods receive privileged physical support/codebook definitions; exact-spin methods are privileged oracles, not image-only competitors.",
        "The visual k-means codebook and PCA axis are learned on the discovery bank; bootstrap intervals condition on this fitted representation.",
        "Only five discrete interaction values are evaluated; no continuous interpolation or extrapolation claim is made by this benchmark.",
        "Each class has 12 calibration and 12 independent test images; image-level bootstrap intervals remain finite-sample and do not establish universal error guarantees.",
        "All configurations use finite 150-sweep Kawasaki runs. The existence of a separate simulator validation record does not establish full equilibration of every benchmark condition.",
        "No real microscopy data, arbitrary lattice rotation/shear, defects, nonperiodic boundaries, or higher-order interactions are validated here.",
    ],
    "analysis_elapsed_seconds": float(time.perf_counter() - t0),
}
out_json = FINAL / "benchmark_analysis.json"
tmp = out_json.with_suffix(".json.tmp")
tmp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
tmp.replace(out_json)

# Visual 1: held-out grid classification accuracy with two-stage bootstrap intervals.
fig, ax = plt.subplots(figsize=(11, 5.5))
labels = [METHOD_LABELS[m] for m in METHODS]
x = np.arange(len(METHODS))
acc = [results[m]["point_estimates"]["accuracy"] for m in METHODS]
lo = [results[m]["bootstrap_95_percentile_ci"]["accuracy"][0] for m in METHODS]
hi = [results[m]["bootstrap_95_percentile_ci"]["accuracy"][1] for m in METHODS]
ax.bar(x, acc)
ax.errorbar(x, acc, yerr=[np.asarray(acc)-lo, np.asarray(hi)-acc], fmt="none", capsize=4, color="black")
ax.set_ylim(0, 1.05); ax.set_ylabel("Held-out accuracy")
ax.set_title("Five-condition interaction discrimination")
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=28, ha="right")
ax.grid(axis="y", alpha=0.25); fig.tight_layout()
fig.savefig(FINAL / "benchmark_accuracy.png", dpi=160); plt.close(fig)

# Visual 2: held-out absolute parameter error.
fig, ax = plt.subplots(figsize=(11, 5.5))
mae = [results[m]["point_estimates"]["mae_w"] for m in METHODS]
lo = [results[m]["bootstrap_95_percentile_ci"]["mae_w"][0] for m in METHODS]
hi = [results[m]["bootstrap_95_percentile_ci"]["mae_w"][1] for m in METHODS]
ax.bar(x, mae)
ax.errorbar(x, mae, yerr=[np.asarray(mae)-lo, np.asarray(hi)-mae], fmt="none", capsize=4, color="black")
ax.set_ylabel("Mean absolute error in w (kBT)")
ax.set_title("Held-out interaction-strength estimation")
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=28, ha="right")
ax.grid(axis="y", alpha=0.25); fig.tight_layout()
fig.savefig(FINAL / "benchmark_mae.png", dpi=160); plt.close(fig)

# Visual 3: confusion matrices for image-input methods; oracle controls remain in JSON/table.
image_methods = ["learned_pair", "all_pair", "physics_pair_observed",
                 "physics_codebook_observed", "pooled_kmeans12"]
fig, axes = plt.subplots(1, len(image_methods), figsize=(17, 3.8))
for ax, method in zip(axes, image_methods):
    cm = np.asarray(results[method]["point_estimates"]["confusion_matrix"], dtype=int)
    im = ax.imshow(cm, vmin=0, vmax=N_PER_SPLIT)
    ax.set_title(METHOD_LABELS[method], fontsize=8)
    ax.set_xticks(range(len(GRID))); ax.set_xticklabels([f"{v:.2f}" for v in GRID], rotation=45, fontsize=7)
    ax.set_yticks(range(len(GRID))); ax.set_yticklabels([f"{v:.2f}" for v in GRID], fontsize=7)
    ax.set_xlabel("Predicted w", fontsize=8)
    ax.set_ylabel("True w", fontsize=8)
    for iy in range(len(GRID)):
        for ix in range(len(GRID)):
            ax.text(ix, iy, str(cm[iy, ix]), ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75, label="Test images")
fig.suptitle("Held-out confusion matrices (12 test images per true class)", y=1.03)
fig.tight_layout()
fig.savefig(FINAL / "benchmark_confusion.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# Human-readable report with all key details.
lines = [
    "# Five-condition Ising descriptor benchmark",
    "",
    "## Design",
    "",
    "Five interaction strengths were evaluated on independent calibration and test banks. Each condition has 12 calibration and 12 held-out test images (120 total). Predictions select the nearest of the five predeclared grid values; this is not a continuous-parameter claim.",
    "",
    "The image pipeline and discovered offset grouping were fitted on the separate unlabeled discovery bank. Numerical inference uses labelled calibration simulations. A stratified image bootstrap resamples both calibration and test images (500 replicates), conditional on the fitted discovery representation.",
    "",
    "## Held-out results",
    "",
    "| Method | Descriptor dimension | Accuracy (95% CI) | MAE w (95% CI) | RMSE w | Bias w |",
    "|---|---:|---:|---:|---:|---:|",
]
for m in METHODS:
    r = results[m]
    p = r["point_estimates"]
    ci = r["bootstrap_95_percentile_ci"]
    lines.append(
        f"| {METHOD_LABELS[m]} | {r['feature_metadata']['dimension']} | "
        f"{p['accuracy']:.3f} ({ci['accuracy'][0]:.3f}–{ci['accuracy'][1]:.3f}) | "
        f"{p['mae_w']:.3f} ({ci['mae_w'][0]:.3f}–{ci['mae_w'][1]:.3f}) | "
        f"{p['rmse_w']:.3f} | {p['bias_w']:+.3f} |"
    )
lines += [
    "",
    "Histogram methods use the notebook's Bhattacharyya-angle statistical distance, arccos(sum(sqrt(p*q))). Pair-moment vectors use pooled within-class Ledoit–Wolf Mahalanobis distance. Classification accuracy, MAE, RMSE and bias are computed on the independent test bank.",
    "",
    "## Simulation efficiency and data integrity",
    "",
    f"- Calibration images: {len(GRID)*N_PER_SPLIT}; held-out test images: {len(GRID)*N_PER_SPLIT}.",
    f"- New Monte Carlo simulations across the five parameter banks: {total_new}.",
    f"- Sum of reported per-bank job execution times: {total_bank_elapsed:.2f} s.",
    f"- Unique calibration/test seeds verified: {len(set(all_seeds))}.",
    "- This analysis job launches no Monte Carlo simulations.",
    "",
    "## Interpretation notes",
    "",
    "- `learned_pair` is based on the offset group(s) discovered from unlabeled images. `all_pair` retains all 12 candidate offset moments.",
    "- `physics_pair_observed` and `physics_codebook_observed` are image-derived but receive privileged physical support/codebook definitions.",
    "- `physics_pair_exact` and `physics_codebook_exact` use exact spins and are privileged evaluation-only oracles, not image-input methods.",
    "- `pooled_kmeans12` is an unlabeled visual codebook comparator.",
    "- A low error on this five-point synthetic grid does not establish transfer to experimental microscopy or arbitrary Hamiltonians.",
    "",
    "## Equilibration and equivalence audit",
    "",
    "The benchmark uses 150-sweep finite Kawasaki runs. The separate simulator validation record is included verbatim in `benchmark_analysis.json`; it must not be interpreted as proof that every benchmark condition is equilibrated.",
    "",
]
if audit_summary is None:
    lines.append("The prior all-pair equivalence audit file was not found in the workspace; no claim about that audit is made here.")
else:
    lines.append(
        f"The prior all-pair equivalence audit was inspected read-only (SHA-256 `{audit_summary['sha256']}`). "
        "Its selected diagnostics are retained in `benchmark_analysis.json`; unresolved or partial outcomes are not promoted to success."
    )
lines += [
    "",
    "## Limitations",
    "",
]
lines.extend(f"- {v}" for v in result["limitations"])
lines += [
    "",
    "## Reproducibility",
    "",
    "The JSON report records exact bank paths and SHA-256 hashes, descriptor definitions, calibration/test sample counts, bootstrap seed and replicate count, discovery setup provenance, simulator validation record, and all reported metrics. Original notebooks are not modified.",
]
report_path = FINAL / "benchmark_report.md"
report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

print(json.dumps({
    "status": "complete",
    "grid": GRID.tolist(),
    "total_calibration_images": len(GRID)*N_PER_SPLIT,
    "total_test_images": len(GRID)*N_PER_SPLIT,
    "new_simulations": total_new,
    "methods": {
        m: {
            "accuracy": results[m]["point_estimates"]["accuracy"],
            "mae_w": results[m]["point_estimates"]["mae_w"],
            "accuracy_ci": results[m]["bootstrap_95_percentile_ci"]["accuracy"],
            "mae_ci": results[m]["bootstrap_95_percentile_ci"]["mae_w"],
        } for m in METHODS
    },
    "audit_found": audit_summary is not None,
    "analysis_elapsed_seconds": result["analysis_elapsed_seconds"],
    "outputs": [
        str(out_json.relative_to(ROOT)).replace("\\", "/"),
        str(report_path.relative_to(ROOT)).replace("\\", "/"),
        "ising_solution/final_benchmark/benchmark_accuracy.png",
        "ising_solution/final_benchmark/benchmark_mae.png",
        "ising_solution/final_benchmark/benchmark_confusion.png",
    ],
}, indent=2))
