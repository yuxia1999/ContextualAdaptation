from pathlib import Path
from zipfile import ZipFile

from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


def _plot_mean(title, curves):
    data_file = Path(__file__).resolve().with_suffix(".zip")
    available = {font.name for font in font_manager.fontManager.ttflist}
    with ZipFile(data_file) as archive, plt.rc_context({
        "font.family": "Arial" if "Arial" in available else "DejaVu Sans",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12.5,
        "legend.fontsize": 9.5,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.bottom": True,
        "axes.spines.left": True,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#473E3C",
        "text.color": "#212121",
        "axes.labelcolor": "#212121",
    }):
        fig, ax = plt.subplots(figsize=(4, 4))
        fig.subplots_adjust(left=0.18, right=0.96, bottom=0.17, top=0.89)
        ax.set_title(title, pad=10, fontsize=12.5)
        ax.set_ylabel("Cooperation rate", fontsize=12)
        ax.tick_params(labelsize=11)
        ax.set_ylim(0, 1)
        ax.set_yticks((0, .25, .5, .75, 1))
        ax.grid(False)
        ax.set_xlabel("Round", fontsize=12)
        ax.set_xlim(1, 40)
        ax.set_xticks((1, 10, 20, 30, 40))
        for filename, color, marker, label in curves:
            with archive.open(filename) as stream:
                values = np.loadtxt(stream, skiprows=1, unpack=True)
            rounds, matrix = values[0], np.ascontiguousarray(values[1:])
            counts = np.isfinite(matrix).sum(axis=0)
            average = np.divide(np.nansum(matrix, axis=0), counts,
                                out=np.full(len(rounds), np.nan), where=counts > 0)
            ax.plot(rounds, average, color=color, linewidth=1.5, marker=marker,
                    markersize=5, markeredgewidth=0, zorder=3, label=label)
        ax.legend(frameon=False, loc="best", handlelength=2.3, fontsize=9.5)
    return fig


def panel_a():
    return _plot_mean(r"$\gamma=1.0$", (
        ("M1_gamma1.tsv", "#4A8FD6", "o", r"$\overline{M}=1.0$"),
        ("M2_gamma1.tsv", "#F2A3AE", "s", r"$\overline{M}=2.0$"),
        ("M4_gamma1.tsv", "#BC082B", "d", r"$\overline{M}=4.0$"),
    ))


def panel_b():
    return _plot_mean(r"$\overline{M}=2.0$", (
        ("M2_gamma-10.tsv", "#A8C8EC", "o", r"$\gamma=-10.0$"),
        ("M2_gamma1.tsv", "#E34B63", "s", r"$\gamma=1.0$"),
        ("M2_gamma10.tsv", "#0957AA", "d", r"$\gamma=10.0$"),
    ))


if __name__ == "__main__":
    output = Path("panels")
    output.mkdir(exist_ok=True)
    for plot in (panel_a, panel_b):
        fig = plot()
        fig.savefig(output / f"{plot.__name__}.svg", facecolor="white")
        plt.close(fig)
