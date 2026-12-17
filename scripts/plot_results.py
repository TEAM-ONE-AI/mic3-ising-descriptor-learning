#!/usr/bin/env python3
"""Generate the README overview from saved numerical evidence."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"reports/results/overview.png")
    args = parser.parse_args()
    c = ROOT/"reports/results/continuous"
    summary = json.loads((c/"training_summary.json").read_text())
    t = json.loads((ROOT/"reports/results/timing/timing_results.json").read_text())["timing_summary"]
    fig, axs = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    green, blue, amber, gray = "#1f5a3d", "#35557a", "#9a5b12", "#777777"
    for ax in axs:
        ax.spines[["top","right"]].set_visible(False)
    with np.load(c/"test_predictions.npz",allow_pickle=False) as p:
        y, predictions = p["y"], p["learned_pair"]
        r2 = 1 - np.sum((y-predictions)**2) / np.sum((y-y.mean())**2)
        axs[0].scatter(y,predictions,s=9,alpha=.4,color=green)
    axs[0].plot([-1,1],[-1,1],"--",color=gray,lw=1)
    axs[0].set(xlabel="True signed strength",ylabel="Predicted strength",title="Independent test · 1,000 images",xlim=(-1.05,1.05),ylim=(-1.05,1.05))
    axs[0].text(.95,.05,f"R² = {r2:.4f}",transform=axs[0].transAxes,ha="right",color=green)
    axs[0].set_aspect("equal")
    sizes=sorted(map(int,summary["learning_curve"]))
    for key,label,col in [("learned_pair","Learned / physics pair",green),("physics_codebook_observed","Physics codebook",amber),("pooled_kmeans12","Visual k-means",blue)]:
        axs[1].plot(sizes,[summary["learning_curve"][str(n)][key]["mae"] for n in sizes],marker="o",ms=4,color=col,label=label)
    axs[1].axvline(250,ls=":",color=green,lw=1)
    axs[1].set(xlabel="Training image budget",ylabel="Nested CV MAE",title="Training-only model selection")
    axs[1].legend(frameon=False,fontsize=8)
    keys=["learned_pair","physics_pair_observed","all_pair","physics_codebook_observed","pooled_kmeans12"]
    labels=["Learned pair","Physics pair","All pairs","Physics codebook","Visual k-means"]
    values=[t[k]["raw_to_prediction_ms"]["median_ms"] for k in keys]
    axs[2].barh(labels,values,color=[green,gray,gray,amber,blue])
    axs[2].invert_yaxis()
    axs[2].set(xlabel="Median inference time (ms)",title="Separate five-grid timing study",xlim=(0,17))
    for i,v in enumerate(values):
        axs[2].text(v+.2,i,f"{v:.2f}",va="center",fontsize=8)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=180,bbox_inches="tight")
    print("Saved",args.output)

if __name__ == "__main__":
    main()
