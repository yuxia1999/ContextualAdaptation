from functools import cache
from pathlib import Path
from zipfile import Path as ArchivePath

import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
from matplotlib.ticker import ScalarFormatter


@cache
def _archive():
    return ArchivePath(Path(__file__).resolve().with_suffix(".zip"))


def _data_path(filename):
    return _archive().joinpath(str(filename))


def _loadtxt(filename, **kwargs):
    with _data_path(filename).open("rb") as stream:
        return np.loadtxt(stream, **kwargs)


def _open_data(filename, mode="r"):
    return _data_path(filename).open(mode, encoding="utf-8")


def _exists(filename):
    return _data_path(filename).is_file()


M_BAR = 200

GAMMAS = [-4.0, 0.0, 1.0, 4.0]

DEGREE_FILE = Path("SF_100_1_degree.txt")

DATA_TEMPLATE = "AverageGroup_SF_100_1_groupNumber_{m_bar}_weighted_gamma_{gamma}.txt"

MARKERS = ["o", "s", "^", "d", "v", "P", "X", "*", "<"]

COLORS = [
    "#f8941e",
    "#0070bb",
    "#c1272c",
    "#458c6e"
]


def read_values(path):
    with _open_data(path) as f:
        return [float(line.strip()) for line in f]


def average_by_degree(x_values, y_values):
    grouped_y_values = defaultdict(list)
    for x, y in zip(x_values, y_values):
        grouped_y_values[x].append(y)

    unique_x_values = sorted(grouped_y_values.keys())
    mean_y_values = [np.mean(grouped_y_values[x]) for x in unique_x_values]
    return unique_x_values, mean_y_values


def plot_degree_and_group_number():
    raw_degrees = read_values(DEGREE_FILE)
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=11)
    fig, ax = plt.subplots(figsize=(4,4))

    for index, gamma in enumerate(GAMMAS):
        data_file = Path(DATA_TEMPLATE.format(m_bar=M_BAR, gamma=gamma))
        if not _exists(data_file):
            continue

        y_values = read_values(data_file)
        min_length = min(len(raw_degrees), len(y_values))
        x_values = [x / 2 for x in raw_degrees[:min_length]]
        y_values = y_values[:min_length]

        unique_x_values, mean_y_values = average_by_degree(x_values, y_values)

        marker = MARKERS[index % len(MARKERS)]
        color = COLORS[index % len(COLORS)]
        ax.plot(x_values, y_values, marker, color=color, alpha=0.35, markersize=4)
        ax.plot(
            unique_x_values,
            mean_y_values,
            marker + "--",
            color=color,
            label=fr"$\gamma = {gamma}$",
        )


    ax.set_xticks([0.0, 10.0, 20.0, 30.0])
    ax.set_xlabel(r"Node degree, $d_i$")
    ax.set_ylabel(r"Group number, $L_i$")
    ax.set_title(fr"$\overline{{M}} = {M_BAR}$")
    ax.set_box_aspect(1)
    ax.legend()
    fig.tight_layout()


def simulation_process(selection_intensity):
    results_M50 = np.zeros(9)
    results_M100_positive_1 = np.zeros(9)
    results_M100_negative_1 = np.zeros(9)
    results_M100_0 = np.zeros(9)

    ite = 20
    time = 2000000000

    for index in range(1,ite+1):
        temp_M50 = _loadtxt(f'data_EDF1/DG_M50_selectionIntenstiy{selection_intensity}_{time}times_{index}.txt')
        temp_M100_positive_1 = _loadtxt(f'data_EDF1/DG_M100_gamma1.0_selectionIntenstiy{selection_intensity}_{time}times_{index}.txt')
        temp_M100_negative_1 = _loadtxt(f'data_EDF1/DG_M100_gamma-1.0_selectionIntenstiy{selection_intensity}_{time}times_{index}.txt')
        temp_M100_0 = _loadtxt(f'data_EDF1/DG_M100_gamma0.0_selectionIntenstiy{selection_intensity}_{time}times_{index}.txt')

        results_M100_0 += temp_M100_0[:,1]
        results_M50 += temp_M50[:,1]
        results_M100_positive_1 += temp_M100_positive_1[:,1]
        results_M100_negative_1 += temp_M100_negative_1[:,1]

    results_M100_0 /= (time*ite*100)
    results_M50 /= (time*ite*50)
    results_M100_positive_1 /= (time*ite*100)
    results_M100_negative_1 /= (time*ite*100)

    b_M50 = temp_M50[:,0]
    b_M100_positive_1 = temp_M100_positive_1[:,0]
    b_M100_negative_1 = temp_M100_negative_1[:,0]
    b_M100_0 = temp_M100_0[:,0]

    return b_M50, b_M100_0, b_M100_negative_1, b_M100_positive_1, results_M50, results_M100_positive_1, results_M100_negative_1, results_M100_0


def panel_b_cooperation_defference(selection_intensity):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=11)

    colors = [ '#458c6e', '#c1272c', '#e69542', '#0070bb']


    b_M50, b_M100_0, b_M100_negative_1, b_M100_positive_1, results_M50, results_M100_positive_1, results_M100_negative_1, results_M100_0 = simulation_process(selection_intensity)
    b_M50_theoretical = np.array([value * 0.001 + 5.48 for value in range(841)])
    b_M100_negative_1_theoretical = np.array([value * 0.001 + 6.16 for value in range(841)])
    b_M100_positive_1_theoretical = np.array([value * 0.001 + 2.67 for value in range(861)])
    b_M100_0_theoretical = np.array([value * 0.001 + 4.0 for value in range(801)])

    k1_M50 = 124.78607381671657
    k2_M50 = 21.024593151714843

    k1_M100_0 = 109.44588795165677
    k2_M100_0 = 24.605459908226607

    k1_M100_negative_1 = 153.90399849262238
    k2_M100_negative_1 = 23.45769829843473

    k1_M100_positive_1 = 89.73796920376826
    k2_M100_positive_1 = 28.5816942413923

    y_M50_theoretical = 0.5+ selection_intensity /4 * (-k1_M50 + k2_M50 * b_M50_theoretical)
    y_M100_negative_1_theoretical = 0.5+ selection_intensity /4 * (-k1_M100_negative_1 + k2_M100_negative_1 * b_M100_negative_1_theoretical)
    y_M100_positive_1_theoretical = 0.5+ selection_intensity /4 * (-k1_M100_positive_1 + k2_M100_positive_1 * b_M100_positive_1_theoretical)
    y_M100_0_theoretical = 0.5+ selection_intensity /4 * (-k1_M100_0 + k2_M100_0 * b_M100_0_theoretical)

    fig, ax = plt.subplots(figsize=(4, 4))

    critical_b_values = [5.935243, 3.139701,  6.560916, 4.448033]

    for i,b in enumerate(critical_b_values):
        ax.axvline(x=b, color = colors[i], linestyle='--', linewidth = 1.5)


    ax.axhline(y=0.5, color='gray', linestyle='--', linewidth = 1.5)


    ax.plot(b_M50_theoretical, y_M50_theoretical, color=colors[0], linewidth = 1.5, label=r'$\overline{M}=1$')
    ax.plot(b_M100_positive_1_theoretical, y_M100_positive_1_theoretical, color=colors[1], linewidth = 1.5, label=r'$\gamma = 1.0$')
    ax.plot(b_M100_negative_1_theoretical, y_M100_negative_1_theoretical, color=colors[2], linewidth = 1.5, label=r'$\gamma = -1.0$')
    ax.plot(b_M100_0_theoretical, y_M100_0_theoretical, color=colors[3], linewidth = 1.5, label=r'$\gamma = 0.0$')

    ax.scatter(b_M50, results_M50, facecolor=colors[0], marker='s', s=50, edgecolor=colors[0], linewidths=1.5)
    ax.scatter(b_M100_positive_1, results_M100_positive_1, facecolor=colors[1], marker='s', s=50, edgecolor=colors[1], linewidths=1.5)
    ax.scatter(b_M100_negative_1, results_M100_negative_1, facecolor=colors[2], marker='s', s=50, edgecolor=colors[2], linewidths=1.5)
    ax.scatter(b_M100_0, results_M100_0, facecolor=colors[3], marker='s', s=50, edgecolor=colors[3], linewidths=1.5)


    ax.set_xlim(2.5,7.2)

    ax.set_ylim(0.48,0.52)
    ax.set_yticks([0.48, 0.49, 0.50, 0.51, 0.52])
    ax.set_xlabel(r'Benefit, $b$', fontsize=11.5)
    ax.set_ylabel(r'Cooperation rate, $\langle x_C\rangle$', fontsize=11.5)


    plt.legend(loc='best')
    plt.title(r'$\overline{M}=2$')


def plot_mutationRate_bc(M, degree, index):
    fig, ax = plt.subplots(figsize=(4.3,4.3))

    filename = f'DonationGame_SF_DB_bcCritical_50_degree{degree}_{index}_M50.txt'
    data_matrix = _loadtxt(filename)
    gamma_set = [1.0]
    colors = ['#458c6e']
    for i, gamma in enumerate(gamma_set):
        rows = data_matrix[np.isclose(data_matrix[:, 0], gamma)]
        u_values = rows[:, 1]
        bc_values = rows[:, 4]

        positive_mask = bc_values >= 0
        negative_mask = bc_values < 0

        plt.scatter(u_values[positive_mask], bc_values[positive_mask], marker='o', s =20, color=colors[i], label=r'$\overline{M} = 1$')

        plt.scatter(u_values[negative_mask], bc_values[negative_mask], marker='o', s =20, color=colors[i])

        if np.any(positive_mask) and np.any(negative_mask):
            last_positive_x = u_values[positive_mask][-1]
            first_negative_x = u_values[negative_mask][0]

            transition_x = (last_positive_x + first_negative_x) / 2

            plt.axvline(x=transition_x, linestyle='--', color=colors[i])

    filename = f'DonationGame_SF_DB_bcCritical_50_degree{degree}_{index}_M{M}.txt'
    data_matrix = _loadtxt(filename)
    gamma_set = [1.0, 0.0]
    colors = ['#c1272c', '#0070bb']
    for i, gamma in enumerate(gamma_set):
        rows = data_matrix[np.isclose(data_matrix[:, 0], gamma)]
        u_values = rows[:, 1]
        bc_values = rows[:, 4]

        positive_mask = bc_values >= 0
        negative_mask = bc_values < 0

        plt.scatter(u_values[positive_mask], bc_values[positive_mask], marker='o', s =20, color=colors[i], label=fr'$\gamma = {gamma}$')

        plt.scatter(u_values[negative_mask], bc_values[negative_mask], marker='o', s =20, color=colors[i])

        if np.any(positive_mask) and np.any(negative_mask):
            last_positive_x = u_values[positive_mask][-1]
            first_negative_x = u_values[negative_mask][0]

            transition_x = (last_positive_x + first_negative_x) / 2

            plt.axvline(x=transition_x, linestyle='--', color=colors[i])

    plt.axhline(y=0.0, linestyle='--', color='grey')
    plt.ticklabel_format(axis = 'y',style='sci',  scilimits=(0,0))

    plt.xlabel(r'Mutation rate, $\mu$')
    plt.ylabel(r'Critical benefit-to-cost threshold, $(b/c)^{\ast}$')
    plt.title(rf'$\bar{{d}} = {degree}, \overline{{M}}=2$')
    plt.legend(loc='upper left')
    plt.xlim(1e-3,1)
    plt.ylim(-5.3e3,5.3e3)
    plt.ylim(-2.13e3,2.13e3)
    plt.yticks([-2e3,-1e3,0,1e3,2e3])

    plt.xscale('log')
    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))


def plot_gamma_bc(M, degree, index):
    filename = f'DonationGame_SF_DB_bcCritical_50_degree{degree}_{index}_M{M}_withInfiniteGamma.txt'
    data_matrix = _loadtxt(filename)
    u_set = [0.001, 0.01, 0.1]
    colors = ['#c1272c', '#458c6e', '#0070bb']
    plt.figure(figsize=(4.2,4.2))

    for i, u in enumerate(u_set):
        rows = data_matrix[np.isclose(data_matrix[:, 1], u)]
        gamma_values = rows[:, 0]
        y_values = rows[:, 4]
        plt.plot(gamma_values, y_values, linestyle='-', marker='o', markersize = 4,linewidth = 2.5, color=colors[i], label=f'u = {u}')

    plt.xlabel(r'Adaptation scaling exponent, $\gamma$')
    plt.ylabel(r'Critical benefit-to-cost threshold, $(b/c)^{\ast}$')
    plt.title(r'$\overline{M}=2$')
    plt.legend(loc = 'lower left')

    plt.xlim(-12.8,12.8)
    plt.xticks([-12.8,-10, -5, 0, 5, 10, 12.8],[r'$-\infty$',r'$-$10', r'$-$5', r'0', r'5', r'10', r'$+\infty$'])
    plt.ylim([2.7, 8.3])


def plot_gamma_bc_subfigure(M, degree, index):


    filename = f'DonationGame_SF_DB_bcCritical_50_degree{degree}_{index}_M{M}_withInfiniteGamma.txt'


    data_matrix = _loadtxt(filename)


    u_set = [0.001, 0.01, 0.1]


    colors = ['#c1272c', '#458c6e', '#0070bb']


    plt.figure(figsize=(2,2))


    for i, u in enumerate(u_set):

        rows = data_matrix[np.isclose(data_matrix[:, 1], u)]


        gamma_values = rows[:, 0]
        y_values = rows[:, 4]


        plt.plot(gamma_values, y_values, linestyle='-', linewidth = 2.5, color=colors[i], label=f'u = {u}')


    plt.xlim(0.5,3.5)
    plt.ylim(2.8,4.2)
    plt.yticks([3.0,  4.0])


def panel_a():
    plot_degree_and_group_number()


def panel_b():
    panel_b_cooperation_defference(0.005)


def panel_c():
    plot_mutationRate_bc(100, 30, 1)


def panel_d():
    plot_gamma_bc(100, 4, 1)
    plot_gamma_bc_subfigure(100, 4, 1)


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
