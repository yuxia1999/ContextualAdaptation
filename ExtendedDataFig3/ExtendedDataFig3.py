"""Reproduce Extended Data Figure 3 (N=200) from the accompanying ZIP archive."""

import argparse
from functools import cache
from pathlib import Path
from statistics import mean
from zipfile import Path as ArchivePath

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PathCollection
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from matplotlib.transforms import Affine2D


@cache
def _archive():
    return ArchivePath(Path(__file__).resolve().with_suffix(".zip"))


def _data_path(filename):
    return _archive().joinpath(str(filename))


def _loadtxt(filename, **kwargs):
    with _data_path(filename).open("rb") as stream:
        return np.loadtxt(stream, **kwargs)


N = 200
GROUPS = (200, 400)
GAMMA = 1.0
MUTATION_RATE = 0.01
SELECTION_INTENSITY = 0.0005
UG_LEVEL_COUNT = 6
GAMES = ("TG", "UG", "SHG", "GEG", "DTG")
DATA_FOLDERS = dict(zip(GAMES, ("EDF3_data", "EDF4_data", "EDF5_data", "EDF6_data", "EDF7_data")))
SIMULATION_PREFIXES = {
    "TG": "data_figure4_panel_a",
    "UG": "data_figure5_panel_a",
    "SHG": "SHG",
    "GEG": "GEG",
    "DTG": "DTG",
}
METRICS = {
    "TG": ("p", "r"),
    "UG": ("p", "q"),
    "SHG": ("h",),
    "GEG": (r"\varphi", r"\omega"),
    "DTG": ("p",),
}
PANELS = "abcdefghijklmnopqrst"
COLORS = ("#c1272c", "#0070bb")
STYLES = ("-", "--")
MARKERS = ("s", "o")
SIMULATION_MU = np.array([
    0.001,
    0.001584893192461114,
    0.0025118864315095794,
    0.003981071705534973,
    0.00630957344480193,
    0.01,
    0.01584893192461114,
    0.025118864315095808,
    0.039810717055349734,
    0.06309573444801933,
    0.1,
    0.1778279410038923,
    0.31622776601683794,
])


def _coefficient_path(game, network, index, m, variation):
    directory = DATA_FOLDERS[game]
    if game == "SHG":
        prefix = "SF" if (network, index) == ("SF", 1) else f"DonationGame_{network}"
        suffix = "_gammaVariation" if variation == "gamma" else ""
        return f"{directory}/{prefix}_DB_bcCritical_{N}_degree4_{index}_M{m}{suffix}.txt"
    if variation == "M":
        return f"{directory}/SC_{network}_DB_{N}_degree4_{index}_M_variation.txt"
    return f"{directory}/StructureCoefficient_{network}_DB_{N}_degree4_{index}_M{m}_{variation}_variation.txt"


def _simulation_prefix(game, m):
    directory = DATA_FOLDERS[game]
    prefix = SIMULATION_PREFIXES[game]
    return f"{directory}/{prefix}_M{m}_gamma{GAMMA}_selectionIntenstiy{SELECTION_INTENSITY}"


def _simulation_points(game, m):
    prefix = _simulation_prefix(game, m)
    sums = _loadtxt(f"{prefix}_pooled.txt", ndmin=2)
    steps = _loadtxt(f"{prefix}_sample_steps.txt", dtype=np.int64, ndmin=1)
    mu = SIMULATION_MU
    if game == "SHG":
        mu, sums = sums[:, 0], sums[:, 1:]
    # Each row pools all independent trajectories at its mutation rate.
    # A step contributes one observation per strategy group.
    return mu, sums / (m * steps[:, None])


def _mutation_coefficients(game, network, index, m):
    data = _loadtxt(_coefficient_path(game, network, index, m, "u"), ndmin=2)
    rows = data[np.isclose(data[:, 0], GAMMA)]
    return rows[:, 1], rows[:, 2:]


def _gamma_coefficients(game, m):
    data = _loadtxt(_coefficient_path(game, "SF", 1, m, "gamma"), ndmin=2)
    rows = data[np.isclose(data[:, 1], MUTATION_RATE) & (np.abs(data[:, 0]) <= 4)]
    return rows[:, 0], rows[:, 2:]


def _rr_gamma_baseline(game):
    variation = "gamma" if game == "SHG" else "M"
    data = _loadtxt(_coefficient_path(game, "RR", 1, 400, variation), ndmin=2)
    return data[:, 0], data[:, -3:]


def _trust_frequency(lambda1, lambda2, lambda3, selection_intensity, b):
    p = 1/2 + selection_intensity * ( lambda1 * 1/12 * (b-1)     - lambda2 * 1/12 + lambda3 * (b-2)/24)
    r = 1/2 + selection_intensity * ( lambda2 * (-b/12)  - lambda3*(b/24) )
    return p,r


def _gift_exchange_frequency(lambda1, lambda2, lambda3, selection_intensity, b):
    phi = 1/2 + selection_intensity * (- lambda2 * 1/6 - lambda3 * 1/12)
    omega = 1/2 + selection_intensity * ((b-1)/12 *lambda1 - lambda2 * (b+1)/12 - lambda3 * 1/12 )
    return phi,omega


def _dictator_frequency(lambda1, lambda2, lambda3, selection_intensity):
    p = 1/2 + selection_intensity * (- lambda2 * 1/6 - lambda3 * 1/12)
    return p


def _ultimatum_frequency(lambda1, lambda2, lambda3, selection_intensity, k):
    # The row-minus-column payoff average gives the positive 1 / (6 * (k - 1)) term for q.
    p_lambda1_coeff = 1 / 12 + 1 / (12 * k)
    p_lambda2_coeff = -5 / 12 + 7 / (12 * k) + (k - 3) * (2 * k - 1) / (6 * k * (k - 1))
    p_lambda3_coeff = 1 / (12 * k) - 1 / (6 * (k - 1))
    q_lambda1_coeff = -1 / 12 - 1 / (12 * k)
    q_lambda2_coeff = 1 / (6 * (k - 1)) - 1 / (12 * k)
    q_lambda3_coeff = 1 / (12 * (k - 1)) - 1 / (12 * k) - 1 / 24
    p = 1 / 2 + selection_intensity * (
        lambda1 * p_lambda1_coeff + lambda2 * p_lambda2_coeff + lambda3 * p_lambda3_coeff
    )
    q = 1 / 2 + selection_intensity * (
        lambda1 * q_lambda1_coeff + lambda2 * q_lambda2_coeff + lambda3 * q_lambda3_coeff
    )
    return p, q


def _observables(game, data):
    first, second, third = np.moveaxis(data, -1, 0)
    delta = SELECTION_INTENSITY
    if game == "TG":
        values = _trust_frequency(first, second, third, delta, 1.5)
    elif game == "UG":
        values = _ultimatum_frequency(first, second, third, delta, UG_LEVEL_COUNT)
    elif game == "SHG":
        r1, r2 = (first + second) / 4, (first - second) / 4
        values = (0.5 + delta / 2 * ((1.5 - 1) * r1 - r2),)
    elif game == "GEG":
        values = _gift_exchange_frequency(first, second, third, delta, 2.0)
    else:
        values = (_dictator_frequency(first, second, third, delta),)
    return np.stack(values, axis=-1)


def _draw_curves(ax, x, means, color, *, std=None):
    for index, style in enumerate(STYLES[:means.shape[1]]):
        y = means[:, index]
        if std is not None:
            ax.fill_between(x, y - std[:, index], y + std[:, index], color=color, alpha=.2)
        if len(x) == 1:
            ax.axhline(y[0], color=color, linestyle=style, linewidth=2)
        else:
            ax.plot(x, y, color=color, linestyle=style, linewidth=2)


def _mutation_with_simulation(ax, game):
    for m, color in zip(GROUPS, COLORS):
        mu, coefficients = _mutation_coefficients(game, "SF", 1, m)
        _draw_curves(ax, mu, _observables(game, coefficients), color)
        sim_mu, observed = _simulation_points(game, m)
        for index, marker in enumerate(MARKERS[:observed.shape[1]]):
            ax.scatter(sim_mu, observed[:, index], marker=marker, color=color, s=36,
                       zorder=2.4, clip_on=True)


def _gamma_by_group(ax, game):
    for m, color in zip(GROUPS, COLORS):
        gamma, coefficients = _gamma_coefficients(game, m)
        _draw_curves(ax, gamma, _observables(game, coefficients), color)


def _mutation_by_network(ax, game):
    for network, color in zip(("SF", "RR"), COLORS):
        mu, first = _mutation_coefficients(game, network, 1, 400)
        rest = [_mutation_coefficients(game, network, index, 400)[1] for index in range(2, 11)]
        values = _observables(game, np.stack([first, *rest]))
        _draw_curves(ax, mu, values.mean(axis=0), color, std=values.std(axis=0))


def _gamma_by_network(ax, game):
    gamma, coefficients = _gamma_coefficients(game, 400)
    _draw_curves(ax, gamma, _observables(game, coefficients), COLORS[0])
    gamma, coefficients = _rr_gamma_baseline(game)
    _draw_curves(ax, gamma, _observables(game, coefficients), COLORS[1])


def _draw_panel(fig, ax, label):
    row, column = divmod(PANELS.index(label), 4)
    game = GAMES[row]
    plots = (_mutation_with_simulation, _gamma_by_group, _mutation_by_network, _gamma_by_network)
    plots[column](ax, game)
    if column in (0, 2):
        ax.set_xscale("log")
        ax.set_xlim(.001, 1)
    else:
        ax.set_xlim(-4, 4)
    format_panel(fig, ax, label, row, column, METRICS[game], COLORS, STYLES)


def _draw_x_axis_title(fig, column):
    center = LAYOUT["x_label_centers"][column]
    label = r"Mutation rate, $\mu$" if column in (0, 2) else r"$\gamma$"
    text_at_ink_center(fig, f"x-label-{column}", label, center, FONTS["axis_label"])


def _plot_panels(labels):
    fig, axes = create_figure(labels)
    for label, ax in axes.items():
        _draw_panel(fig, ax, label)
    for label in labels:
        row, column = divmod(PANELS.index(label), 4)
        if row == len(GAMES) - 1:
            _draw_x_axis_title(fig, column)
    return fig


def create_figure(labels):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    axes = {}
    for label in labels:
        x, y, width, height = LAYOUT["panels"][label]["axes"]
        axes[label] = fig.add_axes((x / WIDTH, 1 - (y + height) / HEIGHT,
                                   width / WIDTH, height / HEIGHT))
    return fig, axes


def text_at_ink_center(fig, label, text, center, size):
    path = TextPath((0, 0), text, size=size, prop=FontProperties(family="Arial"))
    box = path.get_extents()
    x, y = center
    transform = (Affine2D().translate(x - (box.xmin + box.xmax) / 2,
                                    HEIGHT - y - (box.ymin + box.ymax) / 2)
                 .scale(1 / WIDTH, 1 / HEIGHT) + fig.transFigure)
    fig.add_artist(PathPatch(path, transform=transform, facecolor="black", linewidth=0,
                             gid=label, zorder=10))


def data_spans(ax, panel, left, right):
    """Return the y ranges of data artists over a horizontal span of the page."""
    column_x, _, width, _ = panel["axes"]
    scale = ax.xaxis.get_transform()
    x0, x1 = scale.transform(np.asarray(ax.get_xlim()))
    lo, hi = x0 + (np.asarray([left, right]) - column_x) / width * (x1 - x0)
    spans = []
    for line in ax.lines:
        y = np.asarray(line.get_ydata(orig=False))
        if line.get_transform() == ax.get_yaxis_transform():
            spans.append((float(y[0]), float(y[0])))
            continue
        x = scale.transform(np.asarray(line.get_xdata(orig=False)))
        start, end = max(lo, x[0]), min(hi, x[-1])
        if start > end:
            continue
        visible = np.r_[y[(x >= start) & (x <= end)], np.interp([start, end], x, y)]
        spans.append((float(visible.min()), float(visible.max())))
    for collection in ax.collections:
        vertices = ([collection.get_offsets()] if isinstance(collection, PathCollection)
                    else [path.vertices for path in collection.get_paths()])
        for xy in vertices:
            x = scale.transform(xy[:, 0])
            y = xy[(x >= lo) & (x <= hi), 1]
            if y.size:
                spans.append((float(y.min()), float(y.max())))
    return spans


def set_data_limits(ax, panel):
    """Keep the reference legend and gamma annotation clear of the plotted data."""
    x, top, width, height = panel["axes"]
    y0, y1 = ax.dataLim.intervaly
    span = y1 - y0
    lower, upper = y0 - .045 * span, y1 + .045 * span
    legend_left = min(p[0] for p in panel["legend_metrics"]) - 13
    legend_top = min(p[1] for p in panel["legend_headers"]) - 8
    legend_fraction = (top + height - legend_top) / height
    legend_spans = data_spans(ax, panel, legend_left, x + width)
    legend_min = min((a for a, _ in legend_spans), default=upper)
    gamma = panel["gamma_label"]
    if gamma is not None:
        gx, gy = gamma
        annotation = data_spans(ax, panel, gx - 21, gx + 21)
        band = (top + height - gy - 8) / height, (top + height - gy + 8) / height

    for padding in np.arange(0, .81, .02):
        for fraction in (1, .75, .5, .25, 0):
            hi = upper + (1 - fraction) * padding * span
            legend_limit = (legend_min - legend_fraction * hi) / (1 - legend_fraction)
            lo = min(lower, legend_limit) - fraction * padding * span
            if gamma is not None:
                a, b = (lo + t * (hi - lo) for t in band)
                if any(start <= b and stop >= a for start, stop in annotation):
                    continue
            ax.set_ylim(lo, hi)
            return
    raise ValueError("Could not fit the reference annotation within the displayed data range")


def format_panel(fig, ax, label, row, column, metrics, colors, styles):
    panel = LAYOUT["panels"][label]
    left, top, _, height = panel["axes"]
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="both", which="major", length=3.5, width=.8, pad=3.5)
    ax.tick_params(axis="both", which="minor", length=2, width=.6)
    if column == 0:
        ax.tick_params(axis="y", which="major", pad=2)
        fig.text(LAYOUT["y_label_baseline_x"] / WIDTH, 1 - (top + height / 2) / HEIGHT,
                 "Mean value", ha="center", va="baseline", rotation=90, rotation_mode="anchor",
                 fontsize=FONTS["axis_label"], gid=f"y-label-{row}")
    if column in (1, 3):
        ax.set_xticks([-4, -2, 0, 2, 4])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=panel["y_ticks"], min_n_ticks=3))
    formatter = ScalarFormatter(useMathText=True, useOffset=False)
    formatter.set_powerlimits((0, 0))
    ax.yaxis.set_major_formatter(formatter)
    set_data_limits(ax, panel)

    dx, dy = LAYOUT["panel_label_offset"]
    fig.text((left + dx) / WIDTH, 1 - (top + dy) / HEIGHT, label,
             va="baseline", ha="left", fontweight="bold",
             fontsize=FONTS["panel"], gid=f"panel-label-{label}")
    shrink = FONTS["UG_legend_scale"] if row == 1 else 1
    headers = ("1.00", "2.00") if column in (0, 1) else ("SF", "RR")
    for i, (heading, center) in enumerate(zip(headers, panel["legend_headers"], strict=True)):
        text_at_ink_center(fig, f"legend-heading-{label}-{i}", heading, center,
                           FONTS["legend_heading"] * shrink)
    if column in (0, 1):
        corner = (panel["legend_metrics"][0][0], mean(p[1] for p in panel["legend_headers"]))
        text_at_ink_center(fig, f"legend-mbar-{label}", r"$\overline{M}$", corner,
                           FONTS["legend_metric"] * shrink)
    for i, (metric, center) in enumerate(zip(metrics, panel["legend_metrics"], strict=True)):
        text_at_ink_center(fig, f"legend-metric-{label}-{i}", rf"$\langle {metric}\rangle$",
                           center, FONTS["legend_metric"] * shrink)
        for color, segment in zip(colors, panel["legend_swatches"][i], strict=True):
            xs, ys = zip(*segment, strict=True)
            fig.add_artist(Line2D([x / WIDTH for x in xs], [1 - y / HEIGHT for y in ys],
                                  transform=fig.transFigure, color=color, linestyle=styles[i],
                                  linewidth=2 * (xs[1] - xs[0]) / 24,
                                  solid_capstyle="projecting", zorder=9))
    if panel["gamma_label"] is not None:
        middle = (top + height - panel["gamma_label"][1]) / height
        gap = 8 / height
        for start, end in ((0, middle - gap), (middle + gap, 1)):
            ax.plot([1, 1], [start, end], transform=ax.get_xaxis_transform(), color="grey",
                    linestyle="--", linewidth=1.5, zorder=0, scalex=False, scaley=False)
        text_at_ink_center(fig, f"gamma-label-{label}", r"$\gamma$ = 1.0", panel["gamma_label"],
                           FONTS["gamma_label"])


LAYOUT = {
    "page_points": [967.0, 1174.0],
    "y_label_baseline_x": 12.0,
    "panel_label_offset": [-46.0, -4.0],
    "x_label_centers": [[138.816, 1166.688], [387.36, 1164.384], [627.264, 1166.688], [874.08, 1164.384]],
    "font_points": {'panel': 14.5, 'axis_label': 14.0, 'tick': 12.5, 'gamma_label': 12.5, 'legend_heading': 10.5086, 'legend_metric': 11.0365, 'UG_legend_scale': 0.9},
    "panels": {
        "a": {
            "axes": [48.17844, 18.125, 181.35, 180.18],
            "legend_headers": [[177.696, 157.824], [213.12, 157.824]],
            "legend_metrics": [[148.896, 174.816], [148.896, 190.368]],
            "legend_swatches": [[[[167.479, 174.111], [189.552, 174.111]],
                                 [[201.732, 174.11], [223.804, 174.11]]],
                                [[[167.479, 189.846], [189.552, 189.846]],
                                 [[201.734, 189.846], [223.806, 189.846]]]],
            "y_ticks": 6,
            "gamma_label": None,
        },
        "b": {
            "axes": [295.82372, 18.125, 181.35, 180.18],
            "legend_headers": [[429.12, 160.128], [463.68, 158.112]],
            "legend_metrics": [[399.168, 173.952], [399.168, 189.216]],
            "legend_swatches": [[[[417.728, 173.098], [439.801, 173.098]],
                                 [[451.981, 173.097], [474.054, 173.097]]],
                                [[[417.728, 188.833], [439.801, 188.833]],
                                 [[451.983, 188.833], [474.056, 188.833]]]],
            "y_ticks": 7,
            "gamma_label": [412.704, 88.128],
        },
        "c": {
            "axes": [536.42839, 18.125, 181.35, 180.18],
            "legend_headers": [[666.144, 159.84], [700.704, 160.128]],
            "legend_metrics": [[637.056, 173.952], [637.344, 189.216]],
            "legend_swatches": [[[[655.659, 173.099], [677.732, 173.099]],
                                 [[689.911, 173.098], [711.984, 173.098]]],
                                [[[655.659, 188.834], [677.732, 188.834]],
                                 [[689.914, 188.833], [711.986, 188.833]]]],
            "y_ticks": 4,
            "gamma_label": None,
        },
        "d": {
            "axes": [782.54679, 18.125, 181.35, 180.18],
            "legend_headers": [[913.248, 162.144], [947.232, 162.144]],
            "legend_metrics": [[883.872, 175.968], [883.872, 191.52]],
            "legend_swatches": [[[[902.304, 175.128], [924.377, 175.128]],
                                 [[936.556, 175.127], [958.629, 175.127]]],
                                [[[902.304, 190.863], [924.377, 190.863]],
                                 [[936.559, 190.862], [958.631, 190.862]]]],
            "y_ticks": 6,
            "gamma_label": [899.424, 88.128],
        },
        "e": {
            "axes": [48.17845, 252.0616, 181.35, 180.18],
            "legend_headers": [[184.32, 397.152], [216.288, 397.152]],
            "legend_metrics": [[158.4, 410.976], [158.688, 424.8]],
            "legend_swatches": [[[[175.267, 409.868], [195.133, 409.868]],
                                 [[206.094, 409.868], [225.96, 409.868]]],
                                [[[175.267, 424.03], [195.133, 424.03]],
                                 [[206.096, 424.03], [225.962, 424.03]]]],
            "y_ticks": 5,
            "gamma_label": None,
        },
        "f": {
            "axes": [295.82372, 252.06161, 181.35, 180.18],
            "legend_headers": [[425.376, 400.032], [455.904, 400.896]],
            "legend_metrics": [[398.592, 412.704], [395.712, 427.104]],
            "legend_swatches": [[[[415.363, 411.534], [435.228, 411.534]],
                                 [[446.19, 411.533], [466.056, 411.533]]],
                                [[[415.363, 425.696], [435.228, 425.696]],
                                 [[446.192, 425.695], [466.058, 425.695]]]],
            "y_ticks": 4,
            "gamma_label": [413.856, 338.112],
        },
        "g": {
            "axes": [536.42839, 252.06154, 181.35, 180.18],
            "legend_headers": [[673.632, 397.44], [704.16, 397.44]],
            "legend_metrics": [[646.848, 410.112], [646.848, 424.224]],
            "legend_swatches": [[[[663.646, 409.194], [683.511, 409.194]],
                                 [[694.473, 409.193], [714.338, 409.193]]],
                                [[[663.646, 423.355], [683.511, 423.355]],
                                 [[694.475, 423.355], [714.34, 423.355]]]],
            "y_ticks": 5,
            "gamma_label": None,
        },
        "h": {
            "axes": [782.54679, 252.06154, 181.35, 180.18],
            "legend_headers": [[910.368, 400.32], [941.184, 400.32]],
            "legend_metrics": [[883.872, 412.704], [881.28, 427.104]],
            "legend_swatches": [[[[900.622, 411.744], [920.487, 411.744]],
                                 [[931.449, 411.743], [951.314, 411.743]]],
                                [[[900.622, 425.905], [920.487, 425.905]],
                                 [[931.451, 425.905], [951.316, 425.905]]]],
            "y_ticks": 4,
            "gamma_label": [901.152, 338.112],
        },
        "i": {
            "axes": [48.17845, 486.03884, 181.35, 180.18],
            "legend_headers": [[173.376, 633.6], [209.088, 633.6]],
            "legend_metrics": [[144.0, 648.864]],
            "legend_swatches": [[[[162.831, 648.0], [184.904, 648.0]],
                                 [[197.084, 647.999], [219.156, 647.999]]]],
            "y_ticks": 6,
            "gamma_label": None,
        },
        "j": {
            "axes": [295.82372, 486.03887, 181.35, 180.18],
            "legend_headers": [[427.968, 638.784], [461.664, 639.648]],
            "legend_metrics": [[397.728, 652.32]],
            "legend_swatches": [[[[416.493, 651.266], [438.566, 651.266]],
                                 [[450.746, 651.265], [472.819, 651.265]]]],
            "y_ticks": 6,
            "gamma_label": [416.16, 572.544],
        },
        "k": {
            "axes": [536.42838, 486.03884, 181.35, 180.18],
            "legend_headers": [[662.112, 638.496], [696.096, 638.496]],
            "legend_metrics": [[632.448, 651.744]],
            "legend_swatches": [[[[651.224, 651.266], [673.297, 651.266]],
                                 [[685.476, 651.265], [707.549, 651.265]]]],
            "y_ticks": 7,
            "gamma_label": None,
        },
        "l": {
            "axes": [782.54679, 486.03884, 181.35, 180.18],
            "legend_headers": [[911.232, 638.496], [945.504, 638.784]],
            "legend_metrics": [[881.568, 652.32]],
            "legend_swatches": [[[[900.192, 651.339], [922.265, 651.339]],
                                 [[934.444, 651.338], [956.517, 651.338]]]],
            "y_ticks": 6,
            "gamma_label": [902.88, 580.608],
        },
        "m": {
            "axes": [48.17845, 719.79846, 181.35, 180.18],
            "legend_headers": [[172.8, 858.24], [208.512, 858.24]],
            "legend_metrics": [[144.0, 873.216], [144.864, 889.632]],
            "legend_swatches": [[[[162.821, 872.157], [184.893, 872.157]],
                                 [[197.073, 872.156], [219.146, 872.156]]],
                                [[[162.821, 887.893], [184.893, 887.893]],
                                 [[197.075, 887.892], [219.148, 887.892]]]],
            "y_ticks": 5,
            "gamma_label": None,
        },
        "n": {
            "axes": [295.82372, 719.79846, 181.35, 180.18],
            "legend_headers": [[427.968, 862.272], [461.664, 863.424]],
            "legend_metrics": [[394.848, 873.504], [396.0, 889.632]],
            "legend_swatches": [[[[416.536, 874.672], [438.609, 874.672]],
                                 [[450.789, 874.671], [472.862, 874.671]]],
                                [[[416.536, 890.408], [438.609, 890.408]],
                                 [[450.791, 890.407], [472.864, 890.407]]]],
            "y_ticks": 4,
            "gamma_label": [417.888, 798.336],
        },
        "o": {
            "axes": [536.42837, 719.79846, 181.35, 180.18],
            "legend_headers": [[662.112, 861.984], [696.096, 862.272]],
            "legend_metrics": [[632.448, 876.096], [633.312, 891.936]],
            "legend_swatches": [[[[651.215, 874.672], [673.288, 874.672]],
                                 [[685.467, 874.671], [707.54, 874.671]]],
                                [[[651.215, 890.408], [673.288, 890.408]],
                                 [[685.47, 890.407], [707.542, 890.407]]]],
            "y_ticks": 5,
            "gamma_label": None,
        },
        "p": {
            "axes": [782.54679, 719.79846, 181.35, 180.18],
            "legend_headers": [[912.96, 861.984], [947.232, 862.272]],
            "legend_metrics": [[881.856, 876.096], [882.72, 891.936]],
            "legend_swatches": [[[[902.119, 874.672], [924.192, 874.672]],
                                 [[936.371, 874.672], [958.444, 874.672]]],
                                [[[902.119, 890.408], [924.192, 890.408]],
                                 [[936.374, 890.407], [958.446, 890.407]]]],
            "y_ticks": 5,
            "gamma_label": [901.152, 822.24],
        },
        "q": {
            "axes": [48.17844, 953.55808, 181.35, 180.18],
            "legend_headers": [[173.376, 1102.464], [209.088, 1102.464]],
            "legend_metrics": [[144.0, 1118.016]],
            "legend_swatches": [[[[162.823, 1116.311], [184.895, 1116.311]],
                                 [[197.075, 1116.31], [219.148, 1116.31]]]],
            "y_ticks": 4,
            "gamma_label": None,
        },
        "r": {
            "axes": [295.82372, 953.55808, 181.35, 180.18],
            "legend_headers": [[427.968, 1107.36], [461.376, 1108.512]],
            "legend_metrics": [[401.184, 1119.744]],
            "legend_swatches": [[[[416.485, 1119.578], [438.558, 1119.578]],
                                 [[450.738, 1119.577], [472.81, 1119.577]]]],
            "y_ticks": 4,
            "gamma_label": [413.28, 1024.128],
        },
        "s": {
            "axes": [536.42837, 953.55808, 181.35, 180.18],
            "legend_headers": [[662.112, 1107.36], [696.096, 1107.36]],
            "legend_metrics": [[632.448, 1121.184]],
            "legend_swatches": [[[[651.216, 1119.578], [673.288, 1119.578]],
                                 [[685.468, 1119.577], [707.541, 1119.577]]]],
            "y_ticks": 5,
            "gamma_label": None,
        },
        "t": {
            "axes": [782.54679, 953.55808, 181.35, 180.18],
            "legend_headers": [[911.232, 1107.36], [945.504, 1107.36]],
            "legend_metrics": [[881.568, 1121.184]],
            "legend_swatches": [[[[900.184, 1119.65], [922.256, 1119.65]],
                                 [[934.436, 1119.65], [956.508, 1119.65]]]],
            "y_ticks": 3,
            "gamma_label": [900.576, 1024.128],
        },
    },
}
WIDTH, HEIGHT = LAYOUT["page_points"]
FONTS = LAYOUT["font_points"]
RC = {
    "font.family": "Arial",
    "font.size": FONTS["tick"],
    "axes.labelsize": FONTS["axis_label"],
    "xtick.labelsize": FONTS["tick"],
    "ytick.labelsize": FONTS["tick"],
    "axes.linewidth": .8,
    "axes.unicode_minus": True,
    "svg.fonttype": "path",
    "pdf.fonttype": 42,
    "mathtext.fontset": "dejavusans",
}


def panel_a():
    return _plot_panels("a")


def panel_b():
    return _plot_panels("b")


def panel_c():
    return _plot_panels("c")


def panel_d():
    return _plot_panels("d")


def panel_e():
    return _plot_panels("e")


def panel_f():
    return _plot_panels("f")


def panel_g():
    return _plot_panels("g")


def panel_h():
    return _plot_panels("h")


def panel_i():
    return _plot_panels("i")


def panel_j():
    return _plot_panels("j")


def panel_k():
    return _plot_panels("k")


def panel_l():
    return _plot_panels("l")


def panel_m():
    return _plot_panels("m")


def panel_n():
    return _plot_panels("n")


def panel_o():
    return _plot_panels("o")


def panel_p():
    return _plot_panels("p")


def panel_q():
    return _plot_panels("q")


def panel_r():
    return _plot_panels("r")


def panel_s():
    return _plot_panels("s")


def panel_t():
    return _plot_panels("t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined", action="store_true", help="Also export the assembled figure as SVG and PDF.")
    args = parser.parse_args()
    output = Path("panels")
    output.mkdir(exist_ok=True)
    plots = (
        panel_a, panel_b, panel_c, panel_d,
        panel_e, panel_f, panel_g, panel_h,
        panel_i, panel_j, panel_k, panel_l,
        panel_m, panel_n, panel_o, panel_p,
        panel_q, panel_r, panel_s, panel_t,
    )
    with plt.rc_context(RC):
        for plot in plots:
            fig = plot()
            fig.savefig(output / f"{plot.__name__}.svg", bbox_inches="tight")
            plt.close(fig)
        if args.combined:
            fig = _plot_panels(PANELS)
            stem = f"ExtendedDataFig3_combination_N{N}_delta{SELECTION_INTENSITY:g}"
            for extension in ("svg", "pdf"):
                fig.savefig(output / f"{stem}.{extension}")
            plt.close(fig)
