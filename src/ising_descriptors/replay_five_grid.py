"""Recompute the original five-grid analysis in a disposable working directory."""
from pathlib import Path
import json, subprocess, sys, tempfile, math
from ising_descriptors.layout import ROOT, stage_legacy

def load(p):
    return json.loads(p.read_text(encoding="utf-8"))

def main():
    with tempfile.TemporaryDirectory(prefix="ising-grid-") as tmp:
        dest = stage_legacy(Path(tmp))
        rel = Path("ising_solution/final_benchmark/benchmark_analysis.json")
        subprocess.run([sys.executable, "ising_solution/final_benchmark/analyze_five_grid.py"],
                       cwd=dest, check=True, stdout=subprocess.DEVNULL)
        original = load(ROOT / "reports/results/five_grid/benchmark_analysis.json")["results"]
        actual = load(dest / rel)["results"]
        for key in original:
            for metric in ("accuracy", "mae_w"):
                assert math.isclose(actual[key]["point_estimates"][metric],
                                    original[key]["point_estimates"][metric], abs_tol=1e-10)
            print(key, actual[key]["point_estimates"]["accuracy"], actual[key]["point_estimates"]["mae_w"])
        print("PASS: cached five-grid benchmark point metrics (source evidence unchanged).")

if __name__ == "__main__":
    main()
