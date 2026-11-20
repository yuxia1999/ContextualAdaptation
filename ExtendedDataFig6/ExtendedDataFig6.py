from functools import cache
from pathlib import Path
from zipfile import Path as ArchivePath

import matplotlib.pyplot as plt
import numpy as np
from fnmatch import fnmatch


@cache
def _archive():
    return ArchivePath(Path(__file__).resolve().with_suffix(".zip"))


def _data_path(filename):
    return _archive().joinpath(str(filename))


def _loadtxt(filename, **kwargs):
    with _data_path(filename).open("rb") as stream:
        return np.loadtxt(stream, **kwargs)


def _glob(pattern):
    folder, name = str(pattern).rsplit("/", 1)
    return sorted(
        entry.at for entry in _data_path(folder + "/").iterdir()
        if entry.is_file() and fnmatch(entry.name, name)
    )


def load_average_k1k2(data_name, overlineM, mutation_rate, data_dir="data_K1K2"):
    filenames = sorted(_glob(f"{data_dir}/{data_name}_K1K2_*.txt"))
    if not filenames:
        raise FileNotFoundError(f"No files found for {data_dir}/{data_name}_K1K2_*.txt")

    gamma_values = []
    y_values = []
    for filename in filenames:
        data_matrix = _loadtxt(filename)
        data_matrix = np.atleast_2d(data_matrix)
        rows = data_matrix[np.isclose(data_matrix[:, 2], mutation_rate) & np.isclose(data_matrix[:, 0], overlineM)]
        gamma_values.extend(rows[:, 1])
        y_values.extend(rows[:, 5])

    gamma_values = np.array(gamma_values)
    y_values = np.array(y_values)
    gamma_set = np.unique(gamma_values)
    y_mean = np.array([np.mean(y_values[np.isclose(gamma_values, gamma)]) for gamma in gamma_set])

    return gamma_set, y_mean


def plot_gamma_bc(overlineM, mutation_rate, index):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    if index == 0 and mutation_rate == 0.01:
        bc_initial = 52.2579
    elif index == 1 and mutation_rate == 0.01:
        bc_initial = 7.9707
    elif index == 2 and mutation_rate == 0.01:
        bc_initial = 465.2082
    elif index == 3 and mutation_rate == 0.01:
        bc_initial = 6.2735

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    data_name = ["FourthGradeStudent",  "KarateClub", "SouthernWomen","ModeMath"]
    title_name = ["Students",  "Karate Club", "Women", "Superintendents" ]
    num_nodes_set = [24, 34, 18, 30]


    u_set = [mutation_rate]


    colors = ['#c1272c', '#458c6e', '#0070bb']
    plt.axhline(y=bc_initial, linewidth = 2.0, linestyle='-', color=colors[1], label = rf'$\overline{{M}}=1.0$')

    for i, u in enumerate(u_set):
        gamma_values, y_values = load_average_k1k2(data_name[index], overlineM[0], u)

        plt.plot(gamma_values, y_values, linestyle='-', linewidth = 2, color=colors[0], label = rf'$\overline{{M}}={overlineM[0]}$')


    plt.axvline(x=1, linewidth = 1.5, color='grey', linestyle='--')


    plt.xlabel(r'Adaptation scaling exponent, $\gamma$')
    plt.ylabel(r'Critical threshold, $(b/c)^{\ast}$')
    plt.title(f"{title_name[index]}", fontsize=14)
    plt.legend()

    plt.xlim(-10,10)


def plot_gamma_bc_subFig(overlineM, mutation_rate, index):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    if index == 0 and mutation_rate == 0.01:
        bc_initial = 52.2579
    elif index == 1 and mutation_rate == 0.01:
        bc_initial = 7.9707
    elif index == 2 and mutation_rate == 0.01:
        bc_initial = 465.2082
    elif index == 3 and mutation_rate == 0.01:
        bc_initial = 6.2735

    fig, ax = plt.subplots(figsize=(1.75,1.75))

    data_name = ["FourthGradeStudent",  "KarateClub", "SouthernWomen","ModeMath"]
    num_nodes_set = [24, 34, 18, 30]


    u_set = [mutation_rate]


    colors = ['#c1272c', '#458c6e', '#0070bb']
    plt.axhline(y=bc_initial, linewidth = 2.0, linestyle='-', color=colors[1], label = rf'$\overline{{M}}=1.0$')

    for i, u in enumerate(u_set):
        gamma_values, y_values = load_average_k1k2(data_name[index], overlineM[0], u)

        plt.plot(gamma_values, y_values, linestyle='-', linewidth = 2, color=colors[0], label = rf'$\overline{{M}}={overlineM[0]}$')


    plt.axvline(x=1, linewidth = 1.5, color='grey', linestyle='--')


    plt.xlabel(r'Adaptation scaling exponent, $\gamma$')
    plt.ylabel(r'Critical threshold, $(b/c)^{\ast}$')

    plt.legend()

    plt.xlim(-3,5)
    plt.ylim([10,45])


def panel_a():
    plot_gamma_bc([2.0], 0.01, 0)


def panel_b():
    plot_gamma_bc([2.0], 0.01, 1)


def panel_c():
    plot_gamma_bc([2.0], 0.01, 2)
    plot_gamma_bc_subFig([2.0], 0.01, 2)


def panel_d():
    plot_gamma_bc([2.0], 0.01, 3)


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
