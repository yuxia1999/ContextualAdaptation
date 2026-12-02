from csv import DictReader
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


def _exists(filename):
    return _data_path(filename).is_file()


reds   = ["#F2A3AE",
          "#E34B63",
          "#BC082B"
                ]

blues  = ["#A8C8EC",
          "#4A8FD6",
          "#0957AA"
                ]


def _reduce_series_by_round_mode(series, round_mean_mode="all", tail_ratio=0.5):
    if series is None or len(series) == 0:
        return None
    if round_mean_mode == "all":
        return float(np.mean(series))
    if round_mean_mode == "tail":
        start = int(len(series) * (1.0 - tail_ratio))
        start = min(max(start, 0), len(series) - 1)
        return float(np.mean(series[start:]))
    raise ValueError(f"Unsupported round_mean_mode: {round_mean_mode}")


@cache
def _qwen_json_tail_means():
    with _data_path("qwen_json_tail_means.tsv").open("r", encoding="utf-8") as stream:
        return {
            row["series_file"]: tuple(
                float(value) for value in (row["mean_first_metric"], row["mean_second_metric"]) if value
            )
            for row in DictReader(stream, delimiter="\t")
        }


def _mean_metric_value_across_seeds(get_filename, value, indices, row_idx=None, round_mean_mode="all", tail_ratio=0.5):
    per_seed_values = []
    recovered_means = _qwen_json_tail_means() if round_mean_mode == "tail" and tail_ratio == 0.5 else {}
    row_index = 0 if row_idx is None else row_idx
    for idx in indices:
        filename = get_filename(value, idx)
        if filename in recovered_means:
            per_seed_values.append(recovered_means[filename][row_index])
            continue
        if not _exists(filename):
            continue
        data = _loadtxt(filename)
        if data.ndim == 1:
            series = data
        else:
            series = data[0, :] if row_idx is None else data[row_idx, :]
        v = _reduce_series_by_round_mode(series, round_mean_mode=round_mean_mode, tail_ratio=tail_ratio)
        if v is not None:
            per_seed_values.append(v)
    if len(per_seed_values) == 0:
        return np.nan, np.nan
    per_seed_values = np.asarray(per_seed_values, dtype=float)
    return float(np.mean(per_seed_values)), float(np.std(per_seed_values))


def _plot_9metric_grouped_bar(
    condition_values,
    condition_label,
    metrics,
    indices,
    round_mean_mode="all",
    tail_ratio=0.5,
    figsize=(6, 3),
    save_path=None,
    title = None
):
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(metrics))
    width = 0.18
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * width

    if "M" in condition_label:
        colors = [blues[1], reds[0], reds[1], reds[2]]

    elif "gamma" in condition_label:
        colors = [ blues[0], blues[1], reds[1], blues[2]]

    for cond_i, cond_v in enumerate(condition_values):
        bar_heights = []
        bar_errors = []
        for metric in metrics:
            metric_val, metric_std = _mean_metric_value_across_seeds(
                get_filename=metric["get_filename"],
                value=cond_v,
                indices=indices,
                row_idx=metric["row_idx"],
                round_mean_mode=round_mean_mode,
                tail_ratio=tail_ratio,
            )
            if metric["label"] != "DG" and metric["label"] != "SHG":
                metric_val = metric_val /10
                metric_std = metric_std /10
            bar_heights.append(metric_val)
            bar_errors.append(metric_std)
        ax.bar(
            x + offsets[cond_i],
            bar_heights,
            width=width,
            color=colors[cond_i],
            alpha=0.7,


            label=f"{condition_label}={cond_v}",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([m["label"] for m in metrics], rotation=20, ha="right")
    ax.set_ylabel("Mean value", fontsize = 12)

    ax.set_title(f"{title}" if title is not None else "", fontsize = 12)


    ax.legend()

    fig.tight_layout()


def bar_mean_strategy_compareM_all_games_v0303(
    benefit=5.0,
    sigma=1.5,
    times=10000,
    number=10,
    round_mean_mode="all",
    tail_ratio=0.5,
    model_name = "Qwen"
):
    M_values = [1.0, 2.0, 3.0, 4.0]
    model_file_tag = f"_{model_name}" if model_name != "Qwen" else ""
    indices = range(1, number + 1)
    metrics = [
        {
            "label": "DG",
            "row_idx": None,
            "get_filename": lambda M, idx: f"data_{times}times/LLM{model_file_tag}_DG_v2_v0303_N50_deg4_overlineM{M}_gamma1.0_benefit{benefit}_mut0.05_{times}times_seednothing_{idx}_b{benefit}_series.txt",
        },
        {
            "label": "TG_p",
            "row_idx": 0,
            "get_filename": lambda M, idx: f"data_{times}times/LLM{model_file_tag}_letterTG_v0303_N50_deg4_overlineM{M}_gamma1.0_mut0.05_{times}times_seednothing_{idx}_pr_series.txt",
        },
        {
            "label": "TG_r",
            "row_idx": 1,
            "get_filename": lambda M, idx: f"data_{times}times/LLM{model_file_tag}_letterTG_v0303_N50_deg4_overlineM{M}_gamma1.0_mut0.05_{times}times_seednothing_{idx}_pr_series.txt",
        },
        {
            "label": "UG_p",
            "row_idx": 0,
            "get_filename": lambda M, idx: f"data_{times}times/LLM{model_file_tag}_letterUG_v0303_N50_deg4_overlineM{M}_gamma1.0_mut0.05_{times}times_seednothing_{idx}_pr_series.txt",
        },
        {
            "label": "UG_q",
            "row_idx": 1,
            "get_filename": lambda M, idx: f"data_{times}times/LLM{model_file_tag}_letterUG_v0303_N50_deg4_overlineM{M}_gamma1.0_mut0.05_{times}times_seednothing_{idx}_pr_series.txt",
        },
        {
            "label": "SHG",
            "row_idx": None,
            "get_filename": lambda M, idx: f"data_{times}times/LLM{model_file_tag}_SHG_v0303_N50_deg4_overlineM{M}_gamma1.0_mut0.05_{times}times_seednothing_{idx}_b1.0_sigma{sigma}_series.txt",
        },
        {
            "label": "GEG_phi",
            "row_idx": 0,
            "get_filename": lambda M, idx: f"data_{times}times/LLM{model_file_tag}_letterGEG_v0303_N50_deg4_overlineM{M}_gamma1.0_mut0.05_{times}times_seednothing_{idx}_pr_series.txt",
        },
        {
            "label": "GEG_omega",
            "row_idx": 1,
            "get_filename": lambda M, idx: f"data_{times}times/LLM{model_file_tag}_letterGEG_v0303_N50_deg4_overlineM{M}_gamma1.0_mut0.05_{times}times_seednothing_{idx}_pr_series.txt",
        },
        {
            "label": "DTG",
            "row_idx": None,
            "get_filename": lambda M, idx: f"data_{times}times/LLM{model_file_tag}_letterDTG_v0303_N50_deg4_overlineM{M}_gamma1.0_mut0.05_{times}times_seednothing_{idx}_pr_series.txt",
        },
    ]

    save_path = f"SF{model_file_tag}_9metrics_compareM_benefit{benefit}_sigma{sigma}_times{times}_{round_mean_mode}.svg"
    if model_name == "Qwen":
        title_fig = f"Qwen-flash"
    elif model_name == "deepseek":
        title_fig = f"DeepSeek"
    elif model_name == "Gpt5mini":
        title_fig = f"Gpt-4o-mini"

    _plot_9metric_grouped_bar(
        condition_values=M_values,
        condition_label=r"$\overline{M}$",
        metrics=metrics,
        indices=indices,
        round_mean_mode=round_mean_mode,
        tail_ratio=tail_ratio,
        save_path=save_path,
        title = title_fig
    )


def bar_mean_strategy_compareGamma_all_games_v0303(
    benefit=5.0,
    sigma=1.5,
    times=10000,
    number=10,
    round_mean_mode="all",
    tail_ratio=0.5,
    model_name = "Qwen",
    M_value = 2.0
):
    gamma_values = [-10.0, 0.0, 1.0, 10.0]

    model_file_tag = f"_{model_name}" if model_name != "Qwen" else ""
    indices = range(1, number + 1)
    metrics = [
        {
            "label": "DG",
            "row_idx": None,
            "get_filename": lambda gamma, idx: f"data_{times}times/LLM{model_file_tag}_DG_v2_v0303_N50_deg4_overlineM{M_value}_gamma{gamma}_benefit{benefit}_mut0.05_{times}times_seednothing_{idx}_b{benefit}_series.txt",
        },
        {
            "label": "TG_p",
            "row_idx": 0,
            "get_filename": lambda gamma, idx: f"data_{times}times/LLM{model_file_tag}_letterTG_v0303_N50_deg4_overlineM{M_value}_gamma{gamma}_mut0.05_{times}times_seednothing_{idx}_pr_series.txt",
        },
        {
            "label": "TG_r",
            "row_idx": 1,
            "get_filename": lambda gamma, idx: f"data_{times}times/LLM{model_file_tag}_letterTG_v0303_N50_deg4_overlineM{M_value}_gamma{gamma}_mut0.05_{times}times_seednothing_{idx}_pr_series.txt",
        },
        {
            "label": "UG_p",
            "row_idx": 0,
            "get_filename": lambda gamma, idx: f"data_{times}times/LLM{model_file_tag}_letterUG_v0303_N50_deg4_overlineM{M_value}_gamma{gamma}_mut0.05_{times}times_seednothing_{idx}_pr_series.txt",
        },
        {
            "label": "UG_q",
            "row_idx": 1,
            "get_filename": lambda gamma, idx: f"data_{times}times/LLM{model_file_tag}_letterUG_v0303_N50_deg4_overlineM{M_value}_gamma{gamma}_mut0.05_{times}times_seednothing_{idx}_pr_series.txt",
        },
        {
            "label": "SHG",
            "row_idx": None,
            "get_filename": lambda gamma, idx: f"data_{times}times/LLM{model_file_tag}_SHG_v0303_N50_deg4_overlineM{M_value}_gamma{gamma}_mut0.05_{times}times_seednothing_{idx}_b1.0_sigma{sigma}_series.txt",
        },
        {
            "label": "GEG_phi",
            "row_idx": 0,
            "get_filename": lambda gamma, idx: f"data_{times}times/LLM{model_file_tag}_letterGEG_v0303_N50_deg4_overlineM{M_value}_gamma{gamma}_mut0.05_{times}times_seednothing_{idx}_pr_series.txt",
        },
        {
            "label": "GEG_omega",
            "row_idx": 1,
            "get_filename": lambda gamma, idx: f"data_{times}times/LLM{model_file_tag}_letterGEG_v0303_N50_deg4_overlineM{M_value}_gamma{gamma}_mut0.05_{times}times_seednothing_{idx}_pr_series.txt",
        },
        {
            "label": "DTG",
            "row_idx": None,
            "get_filename": lambda gamma, idx: f"data_{times}times/LLM{model_file_tag}_letterDTG_v0303_N50_deg4_overlineM{M_value}_gamma{gamma}_mut0.05_{times}times_seednothing_{idx}_pr_series.txt",
        },
    ]

    save_path = f"SF{model_file_tag}_9metrics_compareGamma_M{M_value}_benefit{benefit}_sigma{sigma}_times{times}_{round_mean_mode}.svg"
    if model_name == "Qwen":
        title_fig = f"Qwen-flash"
    elif model_name == "deepseek":
        title_fig = f"DeepSeek"
    elif model_name == "Gpt5mini":
        title_fig = f"Gpt-4o-mini"

    _plot_9metric_grouped_bar(
        condition_values=gamma_values,
        condition_label=r"$\gamma$",
        metrics=metrics,
        indices=indices,
        round_mean_mode=round_mean_mode,
        tail_ratio=tail_ratio,
        save_path=save_path,
        title = title_fig
    )

MODEL_NAMES = ["Qwen", "deepseek", "Gpt5mini"]

MODEL_LABELS = {
    "Qwen": "Qwen-flash",
    "deepseek": "DeepSeek",
    "Gpt5mini": "GPT-4o-mini",
}

METRIC_SPECS = [
    ("DG", None, "DG"),
    ("TG_p", 0, "letterTG"),
    ("TG_r", 1, "letterTG"),
    ("UG_p", 0, "letterUG"),
    ("UG_q", 1, "letterUG"),
    ("SHG", None, "SHG"),
    ("GEG_phi", 0, "letterGEG"),
    ("GEG_omega", 1, "letterGEG"),
    ("DTG", None, "letterDTG"),
]

MM_PER_INCH = 25.4

SUBPLOT_LEFT = 0.14

SUBPLOT_RIGHT = 0.98

SUBPLOT_BOTTOM = 0.13

SUBPLOT_TOP = 0.98

INNER_BOX_SIZE_OPTIONS_MM = {
    "square_131.022": (131.022, 131.022),
    "wide_131.022x49.973": (131.022, 49.973),
    "tall_74.787x193.686": (74.787, 193.686),
}


def _inner_box_mm_to_figsize_inches(inner_width_mm, inner_height_mm):
    inner_width_inch = inner_width_mm / MM_PER_INCH
    inner_height_inch = inner_height_mm / MM_PER_INCH
    figure_width = inner_width_inch / (SUBPLOT_RIGHT - SUBPLOT_LEFT)
    figure_height = inner_height_inch / (SUBPLOT_TOP - SUBPLOT_BOTTOM)
    return figure_width, figure_height


def _average_rank(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)

    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and np.isclose(values[order[end]], values[order[start]]):
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end

    return ranks


def _minmax_transform(values):
    values = np.asarray(values, dtype=float)
    value_min = float(np.min(values))
    value_max = float(np.max(values))
    if np.isclose(value_max, value_min):
        return np.full_like(values, 0.5, dtype=float)
    return (values - value_min) / (value_max - value_min)


def _transform_values(values, y_mode):
    if y_mode == "rank":
        return _average_rank(values)
    if y_mode == "minmax":
        return _minmax_transform(values)
    raise ValueError(f"Unsupported y_mode: {y_mode}")


def _build_filename(game_tag, model_name, value_name, value, idx, times, benefit, sigma, fixed_M, fixed_gamma):
    model_file_tag = f"_{model_name}" if model_name != "Qwen" else ""

    if value_name == "M":
        M_value = value
        gamma_value = fixed_gamma
    elif value_name == "gamma":
        M_value = fixed_M
        gamma_value = value
    else:
        raise ValueError(f"Unsupported value_name: {value_name}")

    if game_tag == "DG":
        return (
            f"data_{times}times/LLM{model_file_tag}_DG_v2_v0303_N50_deg4_"
            f"overlineM{M_value}_gamma{gamma_value}_benefit{benefit}_mut0.05_"
            f"{times}times_seednothing_{idx}_b{benefit}_series.txt"
        )
    if game_tag == "SHG":
        return (
            f"data_{times}times/LLM{model_file_tag}_SHG_v0303_N50_deg4_"
            f"overlineM{M_value}_gamma{gamma_value}_mut0.05_{times}times_"
            f"seednothing_{idx}_b1.0_sigma{sigma}_series.txt"
        )
    return (
        f"data_{times}times/LLM{model_file_tag}_{game_tag}_v0303_N50_deg4_"
        f"overlineM{M_value}_gamma{gamma_value}_mut0.05_{times}times_"
        f"seednothing_{idx}_pr_series.txt"
    )


def _trend_mean_across_seeds(
    model_name,
    metric_spec,
    value_name,
    value,
    indices,
    times,
    benefit,
    sigma,
    fixed_M,
    fixed_gamma,
    round_mean_mode,
    tail_ratio,
):
    _, row_idx, game_tag = metric_spec
    per_seed_values = []

    for idx in indices:
        filename = _build_filename(
            game_tag=game_tag,
            model_name=model_name,
            value_name=value_name,
            value=value,
            idx=idx,
            times=times,
            benefit=benefit,
            sigma=sigma,
            fixed_M=fixed_M,
            fixed_gamma=fixed_gamma,
        )
        if not _exists(filename):
            continue
        data = _loadtxt(filename)
        if data.ndim == 1:
            series = data
        else:
            series = data[0, :] if row_idx is None else data[row_idx, :]
        reduced = _reduce_series_by_round_mode(
            series=series,
            round_mean_mode=round_mean_mode,
            tail_ratio=tail_ratio,
        )
        if reduced is not None:
            per_seed_values.append(reduced)

    if len(per_seed_values) == 0:
        return np.nan
    return float(np.mean(np.asarray(per_seed_values, dtype=float)))


def _collect_trajectories(
    value_name,
    values,
    times,
    number,
    benefit,
    sigma,
    fixed_M,
    fixed_gamma,
    round_mean_mode,
    tail_ratio,
    y_mode,
):
    indices = range(1, number + 1)
    trajectories = []

    for model_name in MODEL_NAMES:
        for metric_label, row_idx, game_tag in METRIC_SPECS:
            metric_spec = (metric_label, row_idx, game_tag)
            raw_values = []
            for value in values:
                mean_value = _trend_mean_across_seeds(
                    model_name=model_name,
                    metric_spec=metric_spec,
                    value_name=value_name,
                    value=value,
                    indices=indices,
                    times=times,
                    benefit=benefit,
                    sigma=sigma,
                    fixed_M=fixed_M,
                    fixed_gamma=fixed_gamma,
                    round_mean_mode=round_mean_mode,
                    tail_ratio=tail_ratio,
                )
                raw_values.append(mean_value)

            raw_values = np.asarray(raw_values, dtype=float)
            if np.isnan(raw_values).any():
                continue

            trajectories.append(
                {
                    "model_name": model_name,
                    "model_label": MODEL_LABELS[model_name],
                    "metric_label": metric_label,
                    "raw_values": raw_values,
                    "plot_values": _transform_values(raw_values, y_mode=y_mode),
                }
            )

    return trajectories


def _plot_overall_trend(
    trajectories,
    x_values,
    x_ticklabels,
    xlabel,
    line_color,
    accent_color,
    y_mode,
    center_stat,
    inner_box_size_mm,
    highlight_index=None,
):
    inner_width_mm, inner_height_mm = inner_box_size_mm
    figsize = _inner_box_mm_to_figsize_inches(inner_width_mm, inner_height_mm)
    fig, ax = plt.subplots(figsize=figsize)
    x_positions = np.arange(len(x_values), dtype=float)

    plot_matrix = []
    for item in trajectories:
        plot_values = item["plot_values"]
        plot_matrix.append(plot_values)
        ax.plot(
            x_positions,
            plot_values,
            color=line_color,
            alpha=0.20,
            linewidth=1.0,
            zorder=1,
        )

    plot_matrix = np.asarray(plot_matrix, dtype=float)
    q1_values = np.quantile(plot_matrix, 0.25, axis=0)
    q3_values = np.quantile(plot_matrix, 0.75, axis=0)

    if center_stat == "median":
        center_values = np.median(plot_matrix, axis=0)
        center_label = "Median"
    elif center_stat == "mean":
        center_values = np.mean(plot_matrix, axis=0)
        center_label = "Mean"
    else:
        raise ValueError(f"Unsupported center_stat: {center_stat}")

    ax.fill_between(
        x_positions,
        q1_values,
        q3_values,
        color=accent_color,
        alpha=0.25,
        zorder=2,
        label="IQR",
    )
    ax.plot(
        x_positions,
        center_values,
        color=accent_color,
        linewidth=2.8,
        marker="o",
        markersize=5.5,
        zorder=3,
        label=center_label,
    )

    if highlight_index is not None:
        highlight_x = x_positions[highlight_index]
        highlight_y = center_values[highlight_index]
        ax.axvline(
            highlight_x,
            color=accent_color,
            alpha=0.35,
            linewidth=1.2,
            linestyle="--",
            zorder=2.5,
        )
        ax.scatter(
            [highlight_x],
            [highlight_y],
            s=60,
            color=accent_color,
            edgecolor="white",
            linewidth=0.8,
            zorder=4,
            label="gamma=1.0",
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_ticklabels)
    if y_mode == "rank":
        ax.set_ylim(0.8, len(x_values) + 0.2)
        ax.set_yticks(np.arange(1, len(x_values) + 1, dtype=float))
        ax.set_ylabel("Rank")
    elif y_mode == "minmax":
        ax.set_ylim(-0.05, 1.05)
        ax.set_yticks(np.linspace(0.0, 1.0, 3))
        ax.set_ylabel("Normalized value")
    else:
        raise ValueError(f"Unsupported y_mode: {y_mode}")
    ax.set_xlabel(xlabel)
    ax.set_box_aspect(inner_height_mm / inner_width_mm)


    ax.legend(loc="upper left", frameon=False)

    fig.subplots_adjust(
        left=SUBPLOT_LEFT,
        right=SUBPLOT_RIGHT,
        bottom=SUBPLOT_BOTTOM,
        top=SUBPLOT_TOP,
    )


def _plot_trend(value_name, values, xlabel, accent, highlight_index=None):
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["font.size"] = 12
    trajectories = _collect_trajectories(
        value_name, values, 20000, 60, 2.0, 1.5, 2.0, 1.0, "tail", 0.5, "minmax",
    )
    _plot_overall_trend(
        trajectories, values, [str(value) for value in values], xlabel,
        line_color="#4f5d75", accent_color=accent, y_mode="minmax", center_stat="median",
        inner_box_size_mm=INNER_BOX_SIZE_OPTIONS_MM["wide_131.022x49.973"],
        highlight_index=highlight_index,
    )


def panel_a():
    bar_mean_strategy_compareM_all_games_v0303(benefit=2.0, sigma=1.5, times=20000, number=20, round_mean_mode="tail", tail_ratio=0.5, model_name='Gpt5mini')


def panel_b():
    bar_mean_strategy_compareGamma_all_games_v0303(benefit=2.0, sigma=1.5, times=20000, number=20, round_mean_mode="tail", tail_ratio=0.5, model_name='Gpt5mini')


def panel_c():
    bar_mean_strategy_compareM_all_games_v0303(benefit=2.0, sigma=1.5, times=20000, number=20, round_mean_mode="tail", tail_ratio=0.5, model_name='deepseek')


def panel_d():
    bar_mean_strategy_compareGamma_all_games_v0303(benefit=2.0, sigma=1.5, times=20000, number=20, round_mean_mode="tail", tail_ratio=0.5, model_name='deepseek')


def panel_e():
    bar_mean_strategy_compareM_all_games_v0303(
        benefit=2.0, sigma=1.5, times=20000, number=20, round_mean_mode="tail",
        tail_ratio=0.5, model_name="Qwen",
    )


def panel_f():
    bar_mean_strategy_compareGamma_all_games_v0303(
        benefit=2.0, sigma=1.5, times=20000, number=20, round_mean_mode="tail",
        tail_ratio=0.5, model_name="Qwen",
    )


def panel_g():
    _plot_trend("M", [1.0, 2.0, 3.0, 4.0], r"$\overline{M}$", "#c94057")


def panel_h():
    _plot_trend("gamma", [-10.0, 0.0, 1.0, 10.0], r"$\gamma$", "#276fbf", highlight_index=2)


if __name__ == "__main__":
    output = Path("panels")
    output.mkdir(exist_ok=True)
    for plot in (panel_a, panel_b, panel_c, panel_d, panel_e, panel_f, panel_g, panel_h):
        with plt.rc_context():
            plot()
            figures = plt.get_fignums()
            for number, figure in enumerate(figures, 1):
                suffix = f"_{number}" if len(figures) > 1 else ""
                plt.figure(figure).savefig(output / f"{plot.__name__}{suffix}.svg", bbox_inches="tight")
            plt.close("all")
