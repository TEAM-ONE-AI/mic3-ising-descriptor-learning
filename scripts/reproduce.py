#!/usr/bin/env python3
"""Run the final reproducibility workflow from cached data, or generate a fresh bank."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STAGES = {
    "verify": ["scripts/verify_results.py"],
    "discovery": ["-m", "ising_descriptors.replay_discovery"],
    "image": ["-m", "ising_descriptors.demo_image"],
    "continuous": ["-m", "ising_descriptors.replay_continuous"],
    "five-grid": ["-m", "ising_descriptors.replay_five_grid"],
    "tests": ["-m", "unittest", "discover", "-s", "tests", "-t", ".", "-v"],
    "timing": ["-m", "ising_descriptors.timing"],
    "fresh-bank": ["-m", "ising_descriptors.regenerate_bank"],
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=["all", *STAGES])
    args, extra = parser.parse_known_args()
    if extra and args.stage not in {"fresh-bank","timing"}:
        parser.error("Extra arguments are only supported by fresh-bank and timing")
    for stage in ([s for s in STAGES if s not in {"fresh-bank","timing"}] if args.stage == "all" else [args.stage]):
        print(f"\n=== {stage} ===", flush=True)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run([sys.executable, *STAGES[stage], *extra], cwd=ROOT, env=env, check=True)

if __name__ == "__main__":
    main()
