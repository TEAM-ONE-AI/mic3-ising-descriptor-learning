"""Optional fresh signed-strength simulation bank, using the original simulator."""
import argparse
from pathlib import Path
from ising_descriptors.layout import ROOT

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    args = parser.parse_args()
    if not 1 <= args.count <= 1000:
        parser.error("--count must be 1–1000; smaller runs are smoke tests")
    out = args.output_dir.resolve()
    for protected in ("data", "reports", "src", "config", "tests"):
        if out.is_relative_to(ROOT / protected):
            parser.error("Use a new directory outside the archived inputs, results and source")
    if out.exists():
        parser.error("Output directory already exists")
    from ising_descriptors import continuous as reg
    from threadpoolctl import threadpool_limits
    out.mkdir(parents=True, exist_ok=False)
    reg.OUT = out
    reg.N = args.count
    print("Generating fresh simulation bank at", out, flush=True)
    with threadpool_limits(limits=2):
        reg.bank(args.split)
    print("Finished new bank; archived evidence unchanged.", flush=True)

if __name__ == "__main__":
    main()
