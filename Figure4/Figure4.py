from functools import cache
from pathlib import Path
from zipfile import Path as ArchivePath

import matplotlib.pyplot as plt
import numpy as np
from fnmatch import fnmatch
import re
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter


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


MODE_COLOR_MAP = {
    200: "#458c6e",
    400: "#e69542",
}


def _float_token(value):
    return str(float(value))


def _extract_int(pattern, file_name, label):
    match = re.search(pattern, file_name)
    if match is None:
        raise ValueError(f"Cannot parse {label} from file name: {file_name}")
    return int(float(match.group(1)))


def _extract_beta(file_name):
    match = re.search(r"_beta([0-9.]+)", file_name)
    if match is None:
        raise ValueError(f"Cannot parse beta from file name: {file_name}")
    return float(match.group(1))


def _load_active_group_counts(file_path):
    values = _loadtxt(file_path)
    return np.atleast_1d(values).astype(float).flatten()


def _collect_active_group_series(
    game_tag,
    modes,
    gamma,
    selection_intensity,
    beta,
    mutation_group,
    iteration_number,
    index_start,
    index_end,
    extra_tokens=None,
):
    extra_tokens = extra_tokens or []
    gamma_token = _float_token(gamma)
    intensity_token = _float_token(selection_intensity)
    mutation_token = _float_token(mutation_group)

    grouped = {mode: [] for mode in modes}
    for file_path in map(Path, _glob(f"data_200/{game_tag}_withMutation_N200_M*_active_groups.txt")):
        file_name = file_path.name
        required_tokens = [
            f"_gamma{gamma_token}_",
            f"_selectionIntenstiy{intensity_token}_",
            f"_mutationRateGroup{mutation_token}_",
            f"_{iteration_number}times_",
        ]
        if not all(token in file_name for token in required_tokens):
            continue
        if not all(token in file_name for token in extra_tokens):
            continue
        if not np.isclose(_extract_beta(file_name), beta):
            continue

        mode = _extract_int(r"_M(\d+(?:\.\d+)?)_", file_name, "M")
        if mode not in grouped:
            continue

        index = _extract_int(r"times_(\d+)_active_groups\.txt$", file_name, "index")
        if not (index_start <= index <= index_end):
            continue

        grouped[mode].append((index, _load_active_group_counts(file_path)))

    series_by_mode = {}
    for mode, indexed_series in grouped.items():
        if not indexed_series:
            continue
        indexed_series.sort(key=lambda item: item[0])
        lengths = {len(series) for _, series in indexed_series}
        if len(lengths) != 1:
            raise ValueError(f"Inconsistent sample lengths for {game_tag}, M={mode}: {sorted(lengths)}")
        series_by_mode[mode] = indexed_series
    return series_by_mode


def _time_steps(sample_count, iteration_number):
    sample_ids = np.arange(1, sample_count + 1, dtype=np.int64)
    return np.ceil(sample_ids * iteration_number / sample_count).astype(np.int64)


def _style_panel_frame(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color("black")
    ax.tick_params(width=1.0, length=3.5, direction="out")


def _plot_game_panel(ax, series_by_mode, iteration_number, plot_stride):
    if not series_by_mode:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        _style_panel_frame(ax)
        return

    for mode, indexed_series in sorted(series_by_mode.items()):
        color = MODE_COLOR_MAP.get(mode, None)
        step = max(int(plot_stride), 1)
        for index, series in indexed_series:
            time_steps = _time_steps(len(series), iteration_number)
            x_values = np.concatenate(([1], time_steps, [1000000000]))
            y_values = np.concatenate(([mode / 200.0], series / 200.0, [4.0]))
            ax.plot(
                x_values[::step],
                y_values[::step],
                color=color,
                linewidth=1.0,
                alpha=0.15,
                label=rf"$M={mode}$" if index == indexed_series[0][0] else None,
            )

    ax.set_xlabel(r"$t$", fontsize=14)
    ax.set_ylabel(r"$\overline{M}_t$", fontsize=14)
    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.set_xscale("log")
    ax.set_xticks([1,  1000, 1000000, 1000000000])

    _style_panel_frame(ax)


def _add_mode_legend(ax, modes):
    handles = [
        Line2D([0], [0], color=MODE_COLOR_MAP.get(mode, "black"), linewidth=1.5, label=rf"$\overline{{M}}_0={mode/200.0:.1f}$")
        for mode in modes
    ]
    ax.legend(handles=handles, loc="best")


def plot_active_group_time(game_tag, game_name, extra_tokens):
    plt.rcParams["font.family"] = "Arial"
    plt.rc("font", size=12.5)

    modes = (200, 400)
    iteration_number = 100000000
    series_by_mode = _collect_active_group_series(
        game_tag, modes, 1.0, 0.005, 0.99, 0.0, iteration_number, 1, 100,
        extra_tokens=extra_tokens,
    )
    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    _plot_game_panel(ax, series_by_mode, iteration_number, 1)
    plt.title(game_name)
    _add_mode_legend(ax, modes)

POINT_COLOR_CYCLE = ['#0070bb', '#c1272c',  'orange', 'black', '#2ca02c', '#8c564b']

POINT_MARKER = 's'


def _extract_normalized_m(file_name):
    match = re.search(r'_M(\d+(?:\.\d+)?)_', file_name)
    if match is None:
        raise ValueError(f'Cannot parse M from file name: {file_name}')
    return float(match.group(1)) / 200.0


def _load_point_values(file_path):
    values = _loadtxt(file_path)
    return np.atleast_1d(values).astype(float).flatten().tolist()


def _normalize_beta_values(beta_values):
    if np.isscalar(beta_values):
        return [float(beta_values)]
    return [float(beta_value) for beta_value in beta_values]


def _collect_dynamic_points_by_beta(game_tag, gamma, selection_intensity, mutation_group, beta_values, extra_tokens=None):
    extra_tokens = extra_tokens or []
    gamma_token = _float_token(gamma)
    intensity_token = _float_token(selection_intensity)
    mutation_token = _float_token(mutation_group)
    requested_betas = _normalize_beta_values(beta_values)

    grouped_points_by_beta = {}
    for file_path in map(Path, _glob(f'data_200/{game_tag}_withMutation_N200_M*.txt')):
        file_name = file_path.name
        if file_name.endswith('_active_groups.txt'):
            continue
        required_tokens = [
            f'_gamma{gamma_token}_',
            f'_selectionIntenstiy{intensity_token}_',
            f'_mutationRateGroup{mutation_token}_',
        ]
        if not all(token in file_name for token in required_tokens):
            continue
        if not all(token in file_name for token in extra_tokens):
            continue
        beta_value = _extract_beta(file_name)
        if not any(np.isclose(beta_value, requested_beta) for requested_beta in requested_betas):
            continue
        normalized_m = _extract_normalized_m(file_name)
        grouped_points_by_beta.setdefault(beta_value, {}).setdefault(normalized_m, []).append(_load_point_values(file_path))

    points_by_beta = {}
    for beta_value, points_by_m in grouped_points_by_beta.items():
        averaged_points = []
        for normalized_m, value_groups in points_by_m.items():
            mean_values = np.mean(np.array(value_groups, dtype=float), axis=0).tolist()
            averaged_points.append((normalized_m, mean_values))
        averaged_points.sort(key=lambda item: item[0])
        points_by_beta[beta_value] = averaged_points

    return dict(sorted(points_by_beta.items()))


def _build_beta_color_map(points_by_beta):
    return {
        beta_value: POINT_COLOR_CYCLE[index % len(POINT_COLOR_CYCLE)]
        for index, beta_value in enumerate(points_by_beta.keys())
    }


def _plot_single_value_points(ax, points_by_beta, beta_colors):
    for beta_value, points in points_by_beta.items():
        if not points:
            continue
        x_values = [x for x, _ in points]
        y_values = [values[0] for _, values in points]
        ax.plot(
            x_values,
            y_values,
            color=beta_colors[beta_value],
            marker=POINT_MARKER,

            zorder=6,
        )


def _plot_split_double_value_points(ax_first, ax_second, points_by_beta, beta_colors):
    for beta_value, points in points_by_beta.items():
        if not points:
            continue
        x_values = [x for x, _ in points]
        first_values = [values[0] for _, values in points]
        second_values = [values[1] for _, values in points]
        ax_first.plot(
            x_values,
            first_values,
            color=beta_colors[beta_value],
            marker=POINT_MARKER,

            zorder=6,
        )
        ax_second.plot(
            x_values,
            second_values,
            color=beta_colors[beta_value],
            marker=POINT_MARKER,

            zorder=6,
        )


def _add_beta_legend(ax, beta_colors, loc='best', fontsize=None):
    handles, labels = ax.get_legend_handles_labels()
    custom_handles = []
    for beta_value, color in beta_colors.items():
        custom_handles.append(
            Line2D(
                [0],
                [0],
                marker=POINT_MARKER,
                linestyle='None',
                color=color,
                markerfacecolor=color,
                markersize=6,
                label=rf'$\beta = {beta_value}$',
            )
        )
    legend_kwargs = {'loc': loc}
    if fontsize is not None:
        legend_kwargs['fontsize'] = fontsize
    ax.legend(handles + custom_handles, labels + [handle.get_label() for handle in custom_handles], **legend_kwargs)


def plot_M_trustGame(deg, b, mutation_rate, gamma, selection_intensity=0.005, group_mutation_rate=0.0, point_betas=(0.99,)):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, (ax_p, ax_r) = plt.subplots(2, 1, figsize=(3.25, 3.25), sharex=True)
    fig.subplots_adjust(hspace=0.12)

    point_sets = _collect_dynamic_points_by_beta('TG', gamma, selection_intensity, group_mutation_rate, point_betas)
    beta_colors = _build_beta_color_map(point_sets)
    _plot_split_double_value_points(ax_p, ax_r, point_sets, beta_colors)


    ax_p.set_xlim(0.9, 4.1)
    ax_r.set_xlim(0.9, 4.1)
    ax_r.set_yticks([0.42, 0.45, 0.48])
    ax_r.set_ylim(0.415, 0.49)
    ax_p.set_ylabel(r'$\langle p \rangle$', fontsize=14)
    ax_r.set_ylabel(r'$\langle r \rangle$', fontsize=14)
    ax_r.set_xlabel(r'$\overline{M}_0$', fontsize=14)
    ax_p.set_title(fr'$u={mutation_rate}, \gamma={gamma}$')
    _add_beta_legend(ax_p, beta_colors, loc='best', fontsize=12)


def plot_M_ultimatumGame_discrete(deg,  mutation_rate, gamma, selection_intensity=0.005, group_mutation_rate=0.0, point_betas=(0.99,)):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, (ax_p, ax_q) = plt.subplots(2, 1, figsize=(3.25, 3.25), sharex=True)
    fig.subplots_adjust(hspace=0.12)

    point_sets = _collect_dynamic_points_by_beta('UG_discrete', gamma, selection_intensity, group_mutation_rate, point_betas)
    beta_colors = _build_beta_color_map(point_sets)
    _plot_split_double_value_points(ax_p, ax_q, point_sets, beta_colors)


    ax_p.set_xlim(0.9, 4.1)
    ax_q.set_xlim(0.9, 4.1)

    ax_p.set_ylabel(r'$\langle p \rangle$', fontsize=14)
    ax_q.set_ylabel(r'$\langle q \rangle$', fontsize=14)
    ax_q.set_xlabel(r'$\overline{M}_0$', fontsize=14)
    ax_p.set_title(fr'$u={mutation_rate}, \gamma={gamma}$')
    _add_beta_legend(ax_p, beta_colors, loc='best', fontsize=12)


def plot_M_donationGame(gamma, mut, degree, b, delta, group_mutation_rate=0.0, point_betas=(0.99,)):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    point_sets = _collect_dynamic_points_by_beta(
        'DG',
        gamma,
        delta,
        group_mutation_rate,
        point_betas,
        extra_tokens=[f'_benefit_{_float_token(b)}_'],
    )
    beta_colors = _build_beta_color_map(point_sets)
    _plot_single_value_points(ax, point_sets, beta_colors)


    plt.xlabel(r'$\overline{M}_0$', fontsize = 14)
    plt.ylabel(r'$\langle x_C \rangle$', fontsize = 14)
    plt.title(rf'$\bar{{d}} = {degree} , \gamma={gamma}, \mu = {mut}$')
    _add_beta_legend(ax, beta_colors)
    plt.xlim(0.9, 4.1)


def panel_a():
    plot_active_group_time('DG', 'Donation game', ['_benefit_3.0_'])


def panel_b():
    plot_active_group_time('TG', 'Trust game', [])


def panel_c():
    plot_active_group_time('UG_discrete', 'Ultimatum game', [])


def panel_d():
    plot_M_donationGame(1.0, 0.01, 4, 3, 0.005, 0.0, (1.0, 0.99))


def panel_e():
    plot_M_trustGame(4, 1.5, 0.01, 1.0, 0.005, 0.0, (1.0, 0.99))


def panel_f():
    plot_M_ultimatumGame_discrete(4, 0.01, 1.0, 0.005, 0.0, (1.0, 0.99))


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
