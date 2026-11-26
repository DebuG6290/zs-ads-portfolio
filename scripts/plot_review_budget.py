"""Plot the measured DocSync recall and review-budget tradeoff."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("results/docsync_metrics.json"))
    parser.add_argument("--out", type=Path, default=Path("assets/docsync-review-budget.png"))
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    fig.subplots_adjust(left=0.13, right=0.96, top=0.73, bottom=0.20)
    for method, label, color, marker in (
        ("bm25", "BM25", "#284F99", "o"),
        ("rrf_symbol_rerank", "Hybrid + symbol reranking", "#167B70", "s"),
    ):
        curve = metrics["results"][method]["recall_by_review_budget"]
        points = sorted((int(k), v) for k, v in curve.items())
        budgets, recall = zip(*points)
        ax.plot(budgets, recall, color=color, lw=2.1, marker=marker, ms=5.5, label=label)
    fig.text(0.13, 0.92, "DocSync review budget and recall", fontsize=18,
             fontweight="semibold", color="#102A46")
    fig.text(0.13, 0.83, f"{metrics['case_count']} pinned HTTPX and Starlette changes",
             fontsize=10, color="#53677B")
    ax.set(xlabel="Sections reviewed per change", ylabel="Mean recall", xticks=budgets, ylim=(0, 0.85))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis="y", color="#DCE4EC", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#ADBED1")
    ax.tick_params(axis="both", length=0)
    ax.legend(loc="upper left", frameon=False, fontsize=9, borderpad=0.1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    main()
