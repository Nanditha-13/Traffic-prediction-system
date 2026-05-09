"""
Heatmap from verification_summary.csv

Reads results/verification_summary.csv (produced by verify_all_cells.py)
and renders an accuracy heatmap using the final 'cell_value_%' per
route × model. This avoids any recomputation and matches verification.

By default this shows the figure and does not save images to disk.
Uncomment the two savefig lines to persist PNG/PDF if needed.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_heatmap_from_summary(results_dir: str = "results") -> pd.DataFrame:
    summary_path = os.path.join(results_dir, "verification_summary.csv")
    if not os.path.exists(summary_path):
        raise FileNotFoundError(
            f"verification_summary.csv not found at {summary_path}. Run verify_all_cells.py first."
        )

    df = pd.read_csv(summary_path)

    # Build pivot with final cell value per route×model
    pivot = df.pivot_table(
        values="cell_value_%",
        index="route",
        columns="model",
        aggfunc="mean"
    )

    # Sort routes by Ensemble (if present) else by row mean for readability
    if "Ensemble" in pivot.columns:
        pivot = pivot.sort_values(by="Ensemble", ascending=False)
    else:
        pivot["_row_mean_"] = pivot.mean(axis=1)
        pivot = pivot.sort_values(by="_row_mean_", ascending=False).drop(columns=["_row_mean_"])

    plt.figure(figsize=(12, max(6, 0.5 * len(pivot))))
    ax = sns.heatmap(
        pivot,
        annot=True,
        fmt='.1f',
        cmap='RdYlGn',
        vmin=0,
        vmax=100,
        linewidths=0.5,
        linecolor='white',
        cbar_kws={'label': 'ML Model Accuracy (%)'}
    )
    ax.set_title('Verified ML Performance Heatmap (from verification_summary.csv)', fontsize=15, pad=16)
    ax.set_xlabel('Model')
    ax.set_ylabel('Route')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    # Save to results directory
    os.makedirs(results_dir, exist_ok=True)
    out_png = os.path.join(results_dir, 'ml_performance_heatmap_verified.png')
    out_pdf = os.path.join(results_dir, 'ml_performance_heatmap_verified.pdf')
    plt.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(out_pdf, bbox_inches='tight', facecolor='white', edgecolor='none')

    print(f"Saved heatmap to: {out_png} and {out_pdf}")

    plt.show()
    return pivot


if __name__ == "__main__":
    plot_heatmap_from_summary()


