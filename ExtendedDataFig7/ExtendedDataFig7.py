from functools import cache
from pathlib import Path
from zipfile import Path as ArchivePath

import matplotlib.pyplot as plt
import numpy as np


@cache
def _archive():
    return ArchivePath(Path(__file__).resolve().with_suffix(".zip"))


def _data_path(filename):
    return _archive().joinpath(str(filename))


def _loadtxt(filename, **kwargs):
    with _data_path(filename).open("rb") as stream:
        return np.loadtxt(stream, **kwargs)


def extendedDataFig_variance_plot_combined(num_nodes, degree):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)
    fig, ax = plt.subplots(figsize=(4, 4))

    colors = ['#c1272c', '#0070bb', '#458c6e', '#e69542']
    overlineM_list = [1, 2, 3, 4]

    for overlineM in overlineM_list:
        all_gamma = None
        all_weighted_variances = []

        for index in range(1, 101):
            file_name = f"EDF10_data/SF_{num_nodes}_overlineM{overlineM}_degree{degree}_{index}_variance.txt"
            data = _loadtxt(file_name, delimiter=' ')
            gamma = data[:, 0]
            weighted_variance = data[:, 2]

            if all_gamma is None:
                all_gamma = gamma

            all_weighted_variances.append(weighted_variance)

        all_weighted_variances = np.array(all_weighted_variances)

        mean_weighted_variance = np.mean(all_weighted_variances, axis=0)
        std_weighted_variance = np.std(all_weighted_variances, axis=0)

        ax.plot(all_gamma, mean_weighted_variance, color=colors[overlineM-1], label=rf'$\overline{{M}}$ = {overlineM}')

        ax.fill_between(all_gamma,
                        mean_weighted_variance - std_weighted_variance,
                        mean_weighted_variance + std_weighted_variance,
                        color=colors[overlineM-1],
                        alpha=0.2)

    plt.axvline(x=1, linewidth=1.5, color='grey', linestyle='--')
    plt.xlabel(r'$\gamma$')
    plt.ylabel('Variance of $d_i/L_i$')
    plt.title(rf'$\overline{{d}}$ = {degree}')
    plt.xlim(-4, 4)

    plt.legend(frameon=False)


def panel_a():
    extendedDataFig_variance_plot_combined(50, 4)


def panel_b():
    extendedDataFig_variance_plot_combined(50, 6)


def panel_c():
    extendedDataFig_variance_plot_combined(50, 8)


def panel_d():
    extendedDataFig_variance_plot_combined(50, 10)


if __name__ == "__main__":
    output = Path("panels")
    output.mkdir(exist_ok=True)
    for plot in (panel_a, panel_b, panel_c, panel_d,):
        with plt.rc_context():
            plot()
            figures = plt.get_fignums()
            for number, figure in enumerate(figures, 1):
                suffix = f"_{number}" if len(figures) > 1 else ""
                plt.figure(figure).savefig(output / f"{plot.__name__}{suffix}.svg", bbox_inches="tight")
            plt.close("all")
