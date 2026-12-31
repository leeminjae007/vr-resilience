"""Plot participant-level resilience summaries."""

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot_profiles(summary, output):
    """Save one graph method and attack as a two-row grid in the input band order.

    Lines show the mean of participant means, with one sample SD on either side.
    Each column shares its removal axis and each row shares its metric scale.
    """
    if summary["method"].nunique() != 1 or summary["attack"].nunique() != 1:
        raise ValueError("Supply exactly one graph method and one attack")
    methods = {"backbone": "Backbone", "mst": "Spanning tree", "topk": "Top edges"}
    attacks = {"targeted": "Targeted attack", "random": "Random failure"}
    method = methods[summary["method"].iloc[0]]
    attack = attacks[summary["attack"].iloc[0]]
    bands = summary["band"].unique()
    styles = {
        "Positive": ("#C53539", "-"),
        "Neutral": ("#24272D", (0, (2, 2))),
        "Negative": ("#215CB7", (0, (5, 2))),
    }
    labels = {"GE": "Global efficiency", "LCC": "Largest component (nodes)"}
    width = max(4.7, 0.95 + 2.12 * len(bands))
    fig, axes = plt.subplots(
        2, len(bands), squeeze=False, sharex=True, sharey="row", figsize=(width, 5.6)
    )
    try:
        fig.subplots_adjust(
            left=0.78 / width,
            right=1 - 0.22 / width,
            bottom=0.13,
            top=0.81,
            hspace=0.18,
            wspace=0.17,
        )
        fig.suptitle(f"{attack} · {method}", fontsize=13, fontweight="bold", y=0.973)
        panels = summary.groupby(["metric", "band", "condition"], observed=True)
        for row, (metric, label) in enumerate(labels.items()):
            axes[row, 0].set_ylabel(label, fontsize=9, labelpad=6)
            for col, band in enumerate(bands):
                ax = axes[row, col]
                if row == 0:
                    title = "High gamma" if band == "highgamma" else band.capitalize()
                    ax.set_title(title, fontsize=10, fontweight="semibold", pad=7)
                for condition, (color, style) in styles.items():
                    data = panels.get_group((metric, band, condition)).sort_values(
                        "removed_pct"
                    )
                    x = data["removed_pct"].to_numpy(dtype=float)
                    y = data["mean"].to_numpy(dtype=float)
                    sd = data["sd"].to_numpy(dtype=float)
                    ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.12, linewidth=0)
                    ax.plot(x, y, color=color, linestyle=style, linewidth=1.35, label=condition)
                ax.spines[["top", "right"]].set_visible(False)
                ax.spines[["left", "bottom"]].set_color("#9CA4AF")
                ax.set_axisbelow(True)
                ax.grid(axis="y", color="#E4E7EC", linewidth=0.65)
                ax.set_xticks([0, 25, 50, 75, 100])
                ax.set_xlim(0, 100)
                ax.tick_params(labelsize=8, length=2, color="#9CA4AF")
            axes[row, 0].yaxis.set_major_locator(MaxNLocator(nbins=4, integer=metric == "LCC"))
            axes[row, 0].set_ylim(bottom=0)
        fig.legend(
            *axes[0, 0].get_legend_handles_labels(),
            loc="upper center",
            ncol=3,
            frameon=False,
            fontsize=9,
            bbox_to_anchor=(0.5, 0.93),
            columnspacing=1.3,
        )
        fig.supxlabel("Nodes removed (%)", fontsize=10, y=0.046)
        fig.text(
            0.5,
            0.012,
            "Shading indicates ±1 SD across participants",
            ha="center",
            color="#515965",
            fontsize=8,
        )
        fig.savefig(output, dpi=300, facecolor="white")
    finally:
        plt.close(fig)
