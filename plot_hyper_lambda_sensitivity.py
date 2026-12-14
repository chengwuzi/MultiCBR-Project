"""Generate the pre-fusion cross-view contrastive-loss weight chart for Recall@20.

The visual settings follow ``plot_line_demo.py`` as the frozen reference.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter


# ---------------------------------------------------------------------------
# DATA: pre-fusion contrastive learning weight sensitivity, Recall@20.
# ---------------------------------------------------------------------------
SERIES = [
    {
        "label": "Youshu",
        "x": np.arange(6),
        "values": np.array([0.29006, 0.29014, 0.29109, 0.29439, 0.29224, 0.28797]),
        "color": "#1f77b4",
        "marker": "^",
    },
    {
        "label": "iFashion",
        "x": np.arange(6),
        "values": np.array([0.15370, 0.15570, 0.15550, 0.15590, 0.15590, 0.15560]),
        "color": "#2ca02c",
        "marker": "o",
    },
    {
        "label": "NetEase",
        "x": np.arange(6),
        "values": np.array([0.09061, 0.09186, 0.09319, 0.09453, 0.09512, 0.09369]),
        "color": "#ff7f0e",
        "marker": "v",
    },
]

X_TICKS = np.arange(6)
X_TICK_LABELS = ["0", "0.001", "0.003", "0.005", "0.007", "0.009"]

Y_LABEL = "Recall@20"
# Equation (16): λ_a weights the pre-fusion cross-view contrastive loss L_A.
X_LABEL = r"Pre-fusion CL Weight $\lambda_a$"
OUTPUT_STEM = "hyper_anchor_cl_lambda_recall_at_20"

Y_AXIS_BANDS = [
    {
        "ylim": (0.2875, 0.2950),
        "yticks": [0.2880, 0.2920, 0.2940],
    },
    {
        "ylim": (0.1534, 0.1563),
        "yticks": [0.1540, 0.1550, 0.1560],
    },
    {
        "ylim": (0.0902, 0.0955),
        "yticks": [0.0910, 0.0930, 0.0950],
    },
]


# ---------------------------------------------------------------------------
# STYLE: calibrated to the frozen line chart reference.
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.linewidth": 0.8,
        "axes.labelsize": 23,
        "xtick.labelsize": 17,
        "ytick.labelsize": 16,
        "legend.fontsize": 18,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def validate_data() -> None:
    for item in SERIES:
        if len(item["values"]) != len(item["x"]):
            raise ValueError(
                f"{item['label']!r} has {len(item['values'])} values, "
                f"but x contains {len(item['x'])} coordinates."
            )


def plot_series(ax: plt.Axes) -> None:
    for item in SERIES:
        ax.plot(
            item["x"],
            item["values"],
            color=item["color"],
            linestyle="--",
            linewidth=3,
            marker=item["marker"],
            markersize=9,
            label=item["label"],
        )


def add_break_marks(ax_upper: plt.Axes, ax_lower: plt.Axes) -> None:
    diagonal_kwargs = dict(
        marker=[(-1, -0.5), (1, 0.5)],
        markersize=10,
        linestyle="none",
        color="black",
        mec="black",
        mew=1.0,
        clip_on=False,
    )
    ax_upper.plot([0, 1], [0, 0], transform=ax_upper.transAxes, **diagonal_kwargs)
    ax_lower.plot([0, 1], [1, 1], transform=ax_lower.transAxes, **diagonal_kwargs)


def build_figure() -> tuple[plt.Figure, list[plt.Axes]]:
    validate_data()

    fig, axes = plt.subplots(
        3,
        1,
        sharex=True,
        figsize=(8, 5),
        dpi=100,
        gridspec_kw={"height_ratios": [1.2, 1.0, 1.2], "hspace": 0.06},
    )

    for ax, band in zip(axes, Y_AXIS_BANDS):
        plot_series(ax)
        ax.set_ylim(*band["ylim"])
        ax.set_yticks(band["yticks"])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        ax.grid(True, color="#b0b0b0", linewidth=0.8, alpha=1.0)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)

    axes[0].spines["bottom"].set_visible(False)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["bottom"].set_visible(False)
    axes[2].spines["top"].set_visible(False)

    axes[0].tick_params(labelbottom=False, bottom=False)
    axes[1].tick_params(labelbottom=False, bottom=False)
    axes[2].set_xlim(-0.15, 5.15)
    axes[2].set_xticks(X_TICKS)
    axes[2].set_xticklabels(X_TICK_LABELS)
    axes[2].set_xlabel(X_LABEL, labelpad=8)

    add_break_marks(axes[0], axes[1])
    add_break_marks(axes[1], axes[2])

    fig.text(0.035, 0.54, Y_LABEL, va="center", rotation="vertical", fontsize=24)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=3,
        frameon=True,
        fancybox=True,
        shadow=True,
        framealpha=0.95,
        columnspacing=0.9,
        handlelength=2.0,
        handletextpad=0.5,
    )

    fig.subplots_adjust(left=0.215, right=0.965, bottom=0.16, top=0.82)
    return fig, list(axes)


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "figures" / "hyperparameter_sensitivity"
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, _ = build_figure()
    preview_path = output_dir / f"{OUTPUT_STEM}_preview.png"
    paper_png_path = output_dir / f"{OUTPUT_STEM}.png"
    pdf_path = output_dir / f"{OUTPUT_STEM}.pdf"

    fig.savefig(preview_path, dpi=100, facecolor="white")
    fig.savefig(paper_png_path, dpi=600, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)

    print(f"Preview PNG: {preview_path}")
    print(f"600-DPI PNG: {paper_png_path}")
    print(f"PDF: {pdf_path}")


if __name__ == "__main__":
    main()
