from functools import cache
from pathlib import Path
from zipfile import Path as ArchivePath

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter


@cache
def _archive():
    return ArchivePath(Path(__file__).resolve().with_suffix(".zip"))


def _data_path(filename):
    return _archive().joinpath(str(filename))


def _loadtxt(filename, **kwargs):
    with _data_path(filename).open("rb") as stream:
        return np.loadtxt(stream, **kwargs)


def _exists(filename):
    return _data_path(filename).is_file()


def trustGame_pr_frequency_continual(lambda1, lambda2, lambda3, selection_intensity, b):
    p = 1 / 2 + selection_intensity * (
        lambda1 * 1 / 12 * (b - 1) - lambda2 * 1 / 12 + lambda3 * (b - 2) / 24
    )
    r = 1 / 2 + selection_intensity * (lambda2 * (-b / 12) - lambda3 * (b / 24))
    return p, r


def GEG_pew_frequency_continual(lambda1, lambda2, lambda3, selection_intensity, b):
    phi = 1 / 2 + selection_intensity * (-lambda2 * 1 / 6 - lambda3 * 1 / 12)
    omega = 1 / 2 + selection_intensity * (
        (b - 1) / 12 * lambda1 - lambda2 * (b + 1) / 12 - lambda3 * 1 / 12
    )
    return phi, omega


def dictatorGame_pew_frequency_continual(lambda1, lambda2, lambda3, selection_intensity):
    p = 1 / 2 + selection_intensity * (-lambda2 * 1 / 6 - lambda3 * 1 / 12)
    return p


def donationGame_bcCritical(lambda1, lambda2, lambda3):
    return (lambda1 + lambda2 + lambda3) / (lambda1 - lambda2)


def stagHuntGame_frequency(lambda1, lambda2, lambda3, delta, b, sigma):
    k1 = lambda1 + lambda2 + lambda3
    k2 = lambda1 - lambda2
    R1 = (k1 + k2) / 4
    R2 = (k1 - k2) / 4
    return 1 / 2 + delta / 2 * b * ((sigma - 1) * R1 - R2)


def ultimatumGame_pq_frequency_discrete(lambda1, lambda2, lambda3, selection_intensity, k=11):
    p_lambda1_coeff = 1 / 12 + 1 / (12 * k)
    p_lambda2_coeff = -5 / 12 + 7 / (12 * k) + (k - 3) * (2 * k - 1) / (6 * k * (k - 1))
    p_lambda3_coeff = 1 / (12 * k) - 1 / (6 * (k - 1))
    q_lambda1_coeff = -1 / 12 - 1 / (12 * k)
    q_lambda2_coeff = -1 / (6 * (k - 1)) - 1 / (12 * k)
    q_lambda3_coeff = 1 / (12 * (k - 1)) - 1 / (12 * k) - 1 / 24
    p = 1 / 2 + selection_intensity * (
        lambda1 * p_lambda1_coeff + lambda2 * p_lambda2_coeff + lambda3 * p_lambda3_coeff
    )
    q = 1 / 2 + selection_intensity * (
        lambda1 * q_lambda1_coeff + lambda2 * q_lambda2_coeff + lambda3 * q_lambda3_coeff
    )
    return p, q


def get_rigid_lambda_values(u):
    if u == 0.01:
        return 148.2672512892, 84.4095734891, 89.4825127410
    if u == 0.05:
        return 30.1949451476, 12.0306963620, 56.0473050521
    raise ValueError(f"Unsupported mutation rate: {u}")


def _to_tuple(values):
    if isinstance(values, tuple):
        return values
    return (values,)


def load_single_repetition_curve(filename, mutation_rate, point_transform):
    tol = 1e-12
    data = _loadtxt(filename)
    gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T
    mask = np.isclose(u_values, mutation_rate, atol=tol)

    gamma_values_filtered = gamma_values[mask]
    lambda1_filtered = lambda1_values[mask]
    lambda2_filtered = lambda2_values[mask]
    lambda3_filtered = lambda3_values[mask]

    curve_lists = None
    for lambda1, lambda2, lambda3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
        point_values = _to_tuple(point_transform(lambda1, lambda2, lambda3))
        if curve_lists is None:
            curve_lists = [[] for _ in point_values]
        for curve_index, point_value in enumerate(point_values):
            curve_lists[curve_index].append(point_value)

    if curve_lists is None:
        raise ValueError(f"No rows match mutation rate in {filename}")

    curve_values = tuple(np.asarray(curve_list) for curve_list in curve_lists)
    return gamma_values_filtered, curve_values


def get_curve_statistics(ite_number, mutation_rate, point_transform):
    gamma_reference = None
    all_curves = None
    tol = 1e-12

    for index in range(1, ite_number + 1):
        filename = (
            f"data_gammaVariance_corrected/StructureCoefficient_SF_DB_200_degree4_1_M400_"
            f"gamma_variation_repeatation{index}.txt"
        )
        if not _exists(filename):
            continue

        gamma_values_filtered, repetition_curves = load_single_repetition_curve(
            filename,
            mutation_rate,
            point_transform,
        )

        if gamma_reference is None:
            gamma_reference = gamma_values_filtered
            all_curves = [[] for _ in repetition_curves]
        elif gamma_reference.shape != gamma_values_filtered.shape or not np.allclose(
            gamma_reference, gamma_values_filtered, atol=tol
        ):
            raise ValueError(f"Inconsistent gamma grid in {filename}")

        for curve_index, repetition_curve in enumerate(repetition_curves):
            all_curves[curve_index].append(repetition_curve)

    if gamma_reference is None or all_curves is None:
        raise ValueError("No valid repetition files were found.")

    means = []
    stds = []
    for repeated_curves in all_curves:
        curve_matrix = np.vstack(repeated_curves)
        means.append(curve_matrix.mean(axis=0))
        stds.append(curve_matrix.std(axis=0))

    return gamma_reference, means, stds


def plot_series_with_band(x_values, mean_values, std_values, color, linestyle, label):
    plt.plot(
        x_values,
        mean_values,
        linestyle=linestyle,
        linewidth=2.0,
        color=color,
        label=label,
    )
    plt.fill_between(
        x_values,
        mean_values - std_values,
        mean_values + std_values,
        color=color,
        alpha=0.18,
        linewidth=0,
    )


def plot_donationGame_gamma(u, degree, index, ite_number=80):
    plt.rcParams["font.family"] = "Arial"
    plt.rc("font", size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    lambda1_rigid, lambda2_rigid, lambda3_rigid = get_rigid_lambda_values(u)
    hline = donationGame_bcCritical(lambda1_rigid, lambda2_rigid, lambda3_rigid)
    plt.axhline(y=hline, linestyle="-", color="#c1272c", linewidth=2.0, label=r"$\overline{M}=1$")

    gamma_values_filtered, means, stds = get_curve_statistics(
        ite_number,
        u,
        lambda lambda1, lambda2, lambda3: donationGame_bcCritical(lambda1, lambda2, lambda3),
    )
    plot_series_with_band(
        gamma_values_filtered,
        means[0],
        stds[0],
        color="#0070bb",
        linestyle="-",
        label=r"$\overline{M}=2$",
    )

    x_val = 1.0
    plt.axvline(x=x_val, linewidth=1.5, color="grey", linestyle="--")
    y_pos = 4.96
    plt.text(
        x_val - 1,
        y_pos,
        rf"$\gamma$ = {x_val}",
        color="black",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.0),
    )

    plt.xlabel(r"$\gamma$", fontsize=13)
    plt.ylabel(r"Critical ratio, $(b/c)^{\ast}$", fontsize=13)
    plt.title("Donation Game", fontsize=13)

    plt.xlim(-10, 10)
    plt.ylim(2.75, 6.25)
    plt.yticks([3, 4, 5, 6])


def plot_trustGame_gamma(u, degree, b, ite_number=80, selection_intensity=0.005):
    plt.rcParams["font.family"] = "Arial"
    plt.rc("font", size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    mutation_rate = u

    colors = ["#c1272c", "#0070bb"]
    lambda1_rigid, lambda2_rigid, lambda3_rigid = get_rigid_lambda_values(u)

    hline_p, hline_r = trustGame_pr_frequency_continual(
        lambda1_rigid, lambda2_rigid, lambda3_rigid, selection_intensity, b
    )
    plt.axhline(
        y=hline_p,
        linestyle="-",
        color=colors[0],
        linewidth=2.0,
        label=r"$\overline{M}=1$, $\langle p \rangle$",
    )
    plt.axhline(
        y=hline_r,
        linestyle="--",
        color=colors[0],
        linewidth=2.0,
        label=r"$\overline{M}=1$, $\langle r \rangle$",
    )

    gamma_values_filtered, means, stds = get_curve_statistics(
        ite_number,
        mutation_rate,
        lambda lambda1, lambda2, lambda3: trustGame_pr_frequency_continual(lambda1, lambda2, lambda3, selection_intensity, b),
    )
    plot_series_with_band(
        gamma_values_filtered,
        means[0],
        stds[0],
        color=colors[1],
        linestyle="-",
        label=r"$\overline{M}=2$, $\langle p \rangle$",
    )
    plot_series_with_band(
        gamma_values_filtered,
        means[1],
        stds[1],
        color=colors[1],
        linestyle="--",
        label=r"$\overline{M}=2$, $\langle r \rangle$",
    )

    plt.xlim(-10, 10)
    plt.ylim(0.395, 0.505)

    x_val = 1.0
    plt.axvline(x=x_val, linewidth=1.5, color="grey", linestyle="--")

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))

    plt.xlabel(r"$\gamma$", fontsize=13)
    plt.ylabel("Mean value", fontsize=13)
    plt.title("Trust Game", fontsize=13)


def plot_ultimatumGame_discrete_gamma(u, degree, ite_number=100, selection_intensity=0.005, k=11):
    plt.rcParams["font.family"] = "Arial"
    plt.rc("font", size=12.5)

    mutation_rate = u
    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    colors = ["#c1272c", "#0070bb"]

    lambda1_rigid, lambda2_rigid, lambda3_rigid = get_rigid_lambda_values(u)

    hline_p, hline_q = ultimatumGame_pq_frequency_discrete(
        lambda1_rigid, lambda2_rigid, lambda3_rigid, selection_intensity, k
    )
    plt.axhline(
        y=hline_p,
        linestyle="-",
        color=colors[0],
        linewidth=2.0,
        label=r"$\overline{M}=1$, $\langle p \rangle$",
    )
    plt.axhline(
        y=hline_q,
        linestyle="--",
        color=colors[0],
        linewidth=2.0,
        label=r"$\overline{M}=1$, $\langle q \rangle$",
    )

    gamma_values_filtered, means, stds = get_curve_statistics(
        ite_number,
        mutation_rate,
        lambda lambda1, lambda2, lambda3: ultimatumGame_pq_frequency_discrete(lambda1, lambda2, lambda3, selection_intensity, k),
    )
    plot_series_with_band(
        gamma_values_filtered,
        means[0],
        stds[0],
        color=colors[1],
        linestyle="-",
        label=r"$\overline{M}=2$, $\langle p \rangle$",
    )
    plot_series_with_band(
        gamma_values_filtered,
        means[1],
        stds[1],
        color=colors[1],
        linestyle="--",
        label=r"$\overline{M}=2$, $\langle q \rangle$",
    )

    plt.xlim(-10, 10)
    plt.ylim(0.382, 0.518)

    x_val = 1.0
    plt.axvline(x=x_val, linewidth=1.5, color="grey", linestyle="--")

    plt.xlabel(r"$\gamma$", fontsize=13)
    plt.ylabel("Mean value", fontsize=13)
    plt.title("Ultimatum Game", fontsize=13)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))


def plot_stagHuntGame_gamma(u, degree, index, sigma, b, ite_number=80, delta=0.001):
    plt.rcParams["font.family"] = "Arial"
    plt.rc("font", size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    lambda1_rigid, lambda2_rigid, lambda3_rigid = get_rigid_lambda_values(u)
    hline = stagHuntGame_frequency(lambda1_rigid, lambda2_rigid, lambda3_rigid, delta, b, sigma)
    plt.axhline(y=hline, linestyle="-", color="#c1272c", linewidth=2.0, label=r"$\overline{M}=1$")

    gamma_values_filtered, means, stds = get_curve_statistics(
        ite_number,
        u,
        lambda lambda1, lambda2, lambda3: stagHuntGame_frequency(lambda1, lambda2, lambda3, delta, b, sigma),
    )
    plot_series_with_band(
        gamma_values_filtered,
        means[0],
        stds[0],
        color="#0070bb",
        linestyle="-",
        label=r"$\overline{M}=2$",
    )

    x_val = 1.0
    plt.axvline(x=x_val, linewidth=1.5, color="grey", linestyle="--")

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))

    plt.xlabel(r"$\gamma$", fontsize=13)
    plt.ylabel("Mean value", fontsize=13)
    plt.title("Stag-Hunt Game", fontsize=13)

    plt.xlim(-10, 10)
    plt.ylim(0.195, 0.42)


def plot_giftExchangeGame_gamma(mutation_rate, degree, g, ite_number=80, selection_intensity=0.005):
    plt.rcParams["font.family"] = "Arial"
    plt.rc("font", size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    colors = ["#c1272c", "#0070bb"]
    u = mutation_rate

    lambda1_rigid, lambda2_rigid, lambda3_rigid = get_rigid_lambda_values(u)
    phi_rigid, omega_rigid = GEG_pew_frequency_continual(
        lambda1_rigid, lambda2_rigid, lambda3_rigid, selection_intensity, g
    )
    plt.axhline(
        y=phi_rigid,
        linestyle="-",
        color=colors[0],
        linewidth=2.0,
        label=r"$\overline{M}=1$, $\langle \phi \rangle$",
    )
    plt.axhline(
        y=omega_rigid,
        linestyle="--",
        color=colors[0],
        linewidth=2.0,
        label=r"$\overline{M}=1$, $\langle \omega \rangle$",
    )

    gamma_values_filtered, means, stds = get_curve_statistics(
        ite_number,
        u,
        lambda lambda1, lambda2, lambda3: GEG_pew_frequency_continual(lambda1, lambda2, lambda3, selection_intensity, g),
    )
    plot_series_with_band(
        gamma_values_filtered,
        means[0],
        stds[0],
        color=colors[1],
        linestyle="-",
        label=r"$\overline{M}=2$, $\langle \phi \rangle$",
    )
    plot_series_with_band(
        gamma_values_filtered,
        means[1],
        stds[1],
        color=colors[1],
        linestyle="--",
        label=r"$\overline{M}=2$, $\langle \omega \rangle$",
    )

    plt.xlim(-10, 10)
    plt.ylim(0.37, 0.49)

    x_val = 1.0
    plt.axvline(x=x_val, linewidth=1.5, color="grey", linestyle="--")

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))

    plt.xlabel(r"$\gamma$", fontsize=13)
    plt.ylabel("Mean value", fontsize=13)
    plt.title("Gift-Exchange Game", fontsize=13)


def plot_dictatorGame_gamma(mutation_rate, degree, ite_number=80, selection_intensity=0.005):
    plt.rcParams["font.family"] = "Arial"
    plt.rc("font", size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    colors = ["#c1272c", "#0070bb"]

    u = mutation_rate

    lambda1_rigid, lambda2_rigid, lambda3_rigid = get_rigid_lambda_values(u)

    p_rigid = dictatorGame_pew_frequency_continual(
        lambda1_rigid, lambda2_rigid, lambda3_rigid, selection_intensity
    )
    plt.axhline(
        y=p_rigid,
        linestyle="-",
        color=colors[0],
        linewidth=2.0,
        label=r"$\overline{M}=1$, $\langle p \rangle$",
    )
    gamma_values_filtered, means, stds = get_curve_statistics(
        ite_number,
        u,
        lambda lambda1, lambda2, lambda3: dictatorGame_pew_frequency_continual(lambda1, lambda2, lambda3, selection_intensity),
    )
    plot_series_with_band(
        gamma_values_filtered,
        means[0],
        stds[0],
        color=colors[1],
        linestyle="-",
        label=r"$\overline{M}=2$, $\langle p \rangle$",
    )

    plt.xlim(-10, 10)
    plt.ylim(0.37, 0.47)

    x_val = 1.0
    plt.axvline(x=x_val, linewidth=1.5, color="grey", linestyle="--")

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))

    plt.xlabel(r"$\gamma$", fontsize=13)
    plt.ylabel("Mean value", fontsize=13)
    plt.title("Dictator game", fontsize=13)


def panel_a():
    plot_donationGame_gamma(0.01, 4, 1, 100)


def panel_b():
    plot_trustGame_gamma(0.01, 4, 1.5, 100, 0.005)


def panel_c():
    plot_ultimatumGame_discrete_gamma(0.01, 4, 100, 0.005, 6)


def panel_d():
    plot_stagHuntGame_gamma(0.01, 4, 1, 1, 1.5, 100, 0.005)


def panel_e():
    plot_giftExchangeGame_gamma(0.01, 4, 2, 100, 0.005)


def panel_f():
    plot_dictatorGame_gamma(0.01, 4, 100, 0.005)


if __name__ == "__main__":
    output = Path("panels")
    output.mkdir(exist_ok=True)
    for plot in (panel_a, panel_b, panel_c, panel_d, panel_e, panel_f,):
        with plt.rc_context():
            plot()
            figures = plt.get_fignums()
            for number, figure in enumerate(figures, 1):
                suffix = f"_{number}" if len(figures) > 1 else ""
                plt.figure(figure).savefig(output / f"{plot.__name__}{suffix}.svg", bbox_inches="tight")
            plt.close("all")
