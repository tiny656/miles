# -*- coding: utf-8 -*-
import calendar
import math
import sys
from datetime import datetime
from typing import Callable, Optional, TypeVar
import numpy as np

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as tick
from matplotlib.offsetbox import AnnotationBbox, OffsetImage

RUNNER = "RealTiny656"

T = TypeVar("T")
K = TypeVar("K")


THEMES = {
    "dark": {
        "bg": "#202020",
        "text": "#ededed",
        "muted": "#a3a3a3",
        "border": "#4a4a4a",
        "grid": "#666666",
        "line": "#d62728",
        "curr": "#34d399",
        "prev": "#f59e0b",
        "icon": "#34d399",
        "curr_alpha": 0.32,
        "prev_alpha": 0.22,
    },
    "light": {
        "bg": "#ffffff",
        "text": "#1f2328",
        "muted": "#626262",
        "border": "#d4d4d4",
        "grid": "#d4d4d4",
        "line": "#f97316",
        "curr": "#0d9488",
        "prev": "#f59e0b",
        "icon": "#0d9488",
        "curr_alpha": 0.24,
        "prev_alpha": 0.18,
    },
}


def tint_icon(img: np.ndarray, hex_color: str) -> np.ndarray:
    tinted = img.astype(float).copy()
    if tinted.max() > 1.0:
        tinted /= 255.0
    r = int(hex_color[1:3], 16) / 255.0
    g = int(hex_color[3:5], 16) / 255.0
    b = int(hex_color[5:7], 16) / 255.0
    if tinted.ndim == 3 and tinted.shape[-1] == 4:
        mask = tinted[..., 3] > 0.05
        tinted[mask, 0] = r
        tinted[mask, 1] = g
        tinted[mask, 2] = b
    return tinted


def plot_running() -> None:
    plot_running_theme("dark", "miles-dark.svg")
    plot_running_theme("light", "miles-light.svg")


def plot_running_theme(
    theme_name: str = "dark",
    output_path: str = "miles-dark.svg",
    theme_override: Optional[dict] = None,
) -> None:
    theme = {**THEMES[theme_name], **(theme_override or {})}
    bg = theme["bg"]
    text_color = theme["text"]
    muted_color = theme["muted"]
    border_color = theme["border"]
    grid_color = theme["grid"]
    color_curr = theme["curr"]
    color_prev = theme["prev"]

    with plt.xkcd():
        from matplotlib import patheffects

        plt.rcParams.update(
            {
                "path.effects": [
                    patheffects.withStroke(linewidth=4, foreground=bg)
                ],
                "figure.facecolor": bg,
                "axes.edgecolor": text_color,
            }
        )
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        ax.spines[["top", "right"]].set_visible(False)
        locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
        formatter = mdates.ConciseDateFormatter(locator)
        ax.set_facecolor(bg)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)
        ax.tick_params(
            axis="both",
            which="major",
            labelsize="small",
            length=5,
            color=text_color,
            labelcolor=text_color,
        )
        ax.tick_params(
            axis="both",
            which="minor",
            labelsize="small",
            length=5,
            color=text_color,
            labelcolor=text_color,
        )
        ax.set_title(
            "Running is not a sport for health, it is a way of life!", color=text_color
        )

        dts, accs, distances, heart_records, paces = get_running_data()
        this_year = datetime.now().year

        # Filter out short/walking outliers for HR & pace distributions only
        # (keeps cumulative distance and run counts untouched).
        hr_prev, hr_prev_w = [], []
        hr_curr, hr_curr_w = [], []
        pace_prev, pace_prev_w = [], []
        pace_curr, pace_curr_w = [], []
        hr_by_dt = {dt: hr for dt, hr in heart_records}
        for dt, dist, pace in zip(dts, distances, paces):
            if dist < 1.0 or pace > 480:
                continue
            if dt.year == this_year:
                pace_curr.append(pace)
                pace_curr_w.append(dist)
                if dt in hr_by_dt:
                    hr_curr.append(hr_by_dt[dt])
                    hr_curr_w.append(dist)
            elif dt.year < this_year:
                pace_prev.append(pace)
                pace_prev_w.append(dist)
                if dt in hr_by_dt:
                    hr_prev.append(hr_by_dt[dt])
                    hr_prev_w.append(dist)

        ax.plot(dts, accs, color=theme["line"])

        ax2 = plt.axes([0.1, 0.80, 0.32, 0.10], facecolor=bg)
        hr_combined = hr_prev + hr_curr
        hr_combined_w = hr_prev_w + hr_curr_w
        if hr_combined:
            hr_lo, hr_hi = weighted_quantile(
                np.asarray(hr_combined, dtype=float),
                np.asarray(hr_combined_w, dtype=float),
                [0.015, 0.985],
            )
            hr_pad = max((hr_hi - hr_lo) * 0.06, 2.0)
            plot_mirrored_kde(
                ax2,
                hr_prev,
                hr_prev_w,
                hr_curr,
                hr_curr_w,
                (hr_lo - hr_pad, hr_hi + hr_pad),
                title="HR (bpm)",
                this_year=this_year,
                theme=theme,
                show_legend=True,
            )
            ax2.xaxis.set_major_locator(tick.MultipleLocator(10))

        ax3 = plt.axes([0.1, 0.62, 0.32, 0.10], facecolor=bg)
        pace_combined = pace_prev + pace_curr
        pace_combined_w = pace_prev_w + pace_curr_w
        if pace_combined:
            p_lo, p_hi = weighted_quantile(
                np.asarray(pace_combined, dtype=float),
                np.asarray(pace_combined_w, dtype=float),
                [0.02, 0.98],
            )
            p_pad = max((p_hi - p_lo) * 0.05, 5.0)
            plot_mirrored_kde(
                ax3,
                pace_prev,
                pace_prev_w,
                pace_curr,
                pace_curr_w,
                (p_lo - p_pad, p_hi + p_pad),
                title="Pace (/km)",
                this_year=this_year,
                theme=theme,
                show_legend=False,
            )
            ax3.xaxis.set_major_locator(tick.MultipleLocator(30))
        ax3.xaxis.set_major_formatter(tick.FuncFormatter(pace_label_fmt))

        attendance_prev, attendance_this_year = tuple(
            map(make_circular, get_attendance(dts))
        )
        feature = make_circular(
            [
                "Jan",
                "",
                "",
                "Apr",
                "",
                "",
                "Jul",
                "",
                "",
                "Oct",
                "",
                "",
            ]
        )
        angles_deg = make_circular([a for a in range(0, 360, 30)])
        angles_rad = make_circular([a * math.pi / 180 for a in range(0, 360, 30)])

        ax4 = plt.axes([0.105, 0.22, 0.26, 0.26], polar=True)
        ax4.set_facecolor(bg)
        ax4.set_theta_zero_location("N")
        ax4.set_theta_direction(-1)

        (l_prev,) = ax4.plot(
            angles_rad,
            attendance_prev,
            "--",
            linewidth=1.0,
            color=color_prev,
            alpha=0.9,
            zorder=2,
            path_effects=[],
        )
        l_prev.set_sketch_params(0)
        (f_prev,) = ax4.fill(
            angles_rad,
            attendance_prev,
            alpha=0.08,
            zorder=2,
            color=color_prev,
            path_effects=[],
        )
        f_prev.set_sketch_params(0)

        (l_curr,) = ax4.plot(
            angles_rad,
            attendance_this_year,
            "-",
            linewidth=1.5,
            color=color_curr,
            zorder=3,
            path_effects=[],
        )
        l_curr.set_sketch_params(0)
        (f_curr,) = ax4.fill(
            angles_rad,
            attendance_this_year,
            alpha=0.22,
            zorder=3,
            color=color_curr,
            path_effects=[],
        )
        f_curr.set_sketch_params(0)

        ax4.spines["polar"].set_linestyle("--")
        ax4.spines["polar"].set_linewidth(0.6)
        ax4.spines["polar"].set_color(grid_color)
        ax4.spines["polar"].set_sketch_params(0)
        ax4.spines["polar"].set_path_effects([])
        ax4.tick_params(
            axis="x",
            which="major",
            labelsize="xx-small",
            pad=2,
            length=0,
            color=text_color,
            labelcolor=text_color,
        )
        ax4.tick_params(
            axis="y",
            which="major",
            labelsize=5.5,
            length=0,
            color=muted_color,
            labelcolor=muted_color,
        )
        ax4.set_thetagrids(angles_deg[:-1], feature[:-1])
        ax4.set_yticks([25, 50, 75, 100])
        ax4.set_yticklabels(["", "50%", "", "100%"])
        ax4.set_rlabel_position(45)
        ax4.set_ylim(0, 100)
        ax4.grid(visible=True, lw=0.5, ls="--", color=grid_color, alpha=0.6)
        for lbl in ax4.get_xticklabels() + ax4.get_yticklabels():
            lbl.set_path_effects([])
        for gl in ax4.xaxis.get_gridlines() + ax4.yaxis.get_gridlines():
            gl.set_sketch_params(0)
            gl.set_path_effects([])
        fig.text(
            0.1,
            0.53,
            "Attendance (%)",
            ha="left",
            va="bottom",
            fontsize="xx-small",
            color=muted_color,
            path_effects=[],
        )

        years = dts[-1].year - dts[0].year + 1
        distance_this_year = sum(
            [distances[i] for i, dt in enumerate(dts) if dt.year == this_year]
        )
        fig.text(
            0.97,
            0.15,
            f"{RUNNER}\n"
            f"{years} years\n"
            f"{len(dts)} times\n"
            f"total {accs[-1]:.2f}Km\n"
            f"this year {distance_this_year:.2f}Km\n"
            f"latest {dts[-1]: %Y-%m-%d} {distances[-1]:.2f}Km",
            ha="right",
            va="bottom",
            fontsize="small",
            linespacing=1.5,
            color=text_color,
        )
        img = tint_icon(plt.imread("runner.png"), theme["icon"])
        ax.add_artist(
            AnnotationBbox(
                OffsetImage(img, zoom=0.03),
                (0.95, 0.05),
                xycoords="axes fraction",
                frameon=False,
            )
        )
        fig.savefig(output_path)
        plt.close(fig)


def weighted_quantile(
    values: np.ndarray, weights: np.ndarray, quantiles: list[float]
) -> np.ndarray:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w) - 0.5 * w
    cdf /= np.sum(w)
    return np.interp(quantiles, cdf, v)


def weighted_kde(
    values: np.ndarray, weights: np.ndarray, grid: np.ndarray
) -> np.ndarray:
    w = weights / np.sum(weights)
    mean = float(np.sum(w * values))
    std = float(np.sqrt(np.sum(w * (values - mean) ** 2)))
    q25, q75 = weighted_quantile(values, weights, [0.25, 0.75])
    iqr_sigma = (q75 - q25) / 1.34
    scale = min(std, iqr_sigma) if iqr_sigma > 0 else std
    if scale <= 0:
        scale = 1.0
    n_eff = float(np.sum(weights) ** 2 / np.sum(weights ** 2))
    bw = 0.9 * scale * (n_eff ** (-0.2))
    diff = (grid[:, None] - values[None, :]) / bw
    density = np.exp(-0.5 * diff ** 2) @ w / (bw * math.sqrt(2.0 * math.pi))
    return density


def plot_mirrored_kde(
    ax,
    prev_vals: list[float],
    prev_weights: list[float],
    curr_vals: list[float],
    curr_weights: list[float],
    xlim: tuple[float, float],
    title: str,
    this_year: int,
    theme: dict,
    show_legend: bool = False,
) -> None:
    bg = theme["bg"]
    color_prev = theme["prev"]
    color_curr = theme["curr"]
    muted = theme["muted"]
    border = theme["border"]

    grid = np.linspace(xlim[0], xlim[1], 240)
    d_prev = (
        weighted_kde(
            np.asarray(prev_vals, dtype=float),
            np.asarray(prev_weights, dtype=float),
            grid,
        )
        if len(prev_vals) >= 2
        else np.zeros_like(grid)
    )
    d_curr = (
        weighted_kde(
            np.asarray(curr_vals, dtype=float),
            np.asarray(curr_weights, dtype=float),
            grid,
        )
        if len(curr_vals) >= 2
        else np.zeros_like(grid)
    )
    max_d = max(float(np.max(d_prev)), float(np.max(d_curr)), 1e-9)

    baseline = ax.axhline(0, color=border, linewidth=0.7, path_effects=[])
    baseline.set_sketch_params(0)

    def _draw_half(
        vals, weights, density, sign: int, color: str, fill_alpha: float, line_w: float
    ) -> None:
        if len(vals) < 2:
            return
        v = np.asarray(vals, dtype=float)
        w = np.asarray(weights, dtype=float)
        poly = ax.fill_between(
            grid,
            0,
            sign * density,
            facecolor=color,
            alpha=fill_alpha,
            edgecolor="none",
            path_effects=[],
        )
        poly.set_sketch_params(0)
        (line,) = ax.plot(
            grid,
            sign * density,
            color=color,
            linewidth=line_w,
            path_effects=[],
        )
        line.set_sketch_params(0)

        w_med = float(weighted_quantile(v, w, [0.5])[0])
        y_med = float(np.interp(w_med, grid, density))
        (l_med,) = ax.plot(
            [w_med, w_med],
            [0, sign * y_med],
            color=color,
            linewidth=1.3,
            linestyle="-",
            alpha=0.95,
            path_effects=[],
        )
        l_med.set_sketch_params(0)
        (dot,) = ax.plot(
            [w_med],
            [sign * y_med],
            marker="o",
            markersize=2.8,
            color=color,
            markeredgecolor=bg,
            markeredgewidth=0.6,
            path_effects=[],
            zorder=5,
        )
        dot.set_sketch_params(0)

    _draw_half(
        prev_vals,
        prev_weights,
        d_prev,
        -1,
        color_prev,
        fill_alpha=theme["prev_alpha"],
        line_w=1.2,
    )
    _draw_half(
        curr_vals,
        curr_weights,
        d_curr,
        1,
        color_curr,
        fill_alpha=theme["curr_alpha"],
        line_w=1.5,
    )

    ax.set_xlim(xlim)
    ax.set_ylim(-max_d * 1.18, max_d * 1.18)
    ax.set_yticklabels([])
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(
        axis="x",
        which="major",
        labelsize="xx-small",
        length=2,
        width=0.6,
        pad=2,
        color=border,
        labelcolor=muted,
    )
    ax.tick_params(
        axis="y",
        which="major",
        labelsize="xx-small",
        length=0,
        color=muted,
        labelcolor=muted,
    )
    for lbl in ax.get_xticklabels():
        lbl.set_path_effects([])

    ax.text(
        0.0,
        1.05,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize="xx-small",
        color=muted,
        path_effects=[],
    )
    if show_legend:
        for dot_x, txt_x, txt, col in (
            (0.65, 0.68, f"{this_year}", color_curr),
            (0.84, 0.87, f"<{this_year}", color_prev),
        ):
            (lg_dot,) = ax.plot(
                [dot_x],
                [1.13],
                marker="o",
                markersize=3.0,
                color=col,
                transform=ax.transAxes,
                clip_on=False,
                path_effects=[],
            )
            lg_dot.set_sketch_params(0)
            ax.text(
                txt_x,
                1.05,
                txt,
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=5.8,
                color=col,
                path_effects=[],
            )


def pace_label_fmt(val: float, pos) -> str:
    min = val // 60
    sec = val % 60
    return f"{min:.0f}'{sec:02.0f}\""


def make_circular(lst: list[T]) -> list[T]:
    if len(lst) > 1:
        lst.append(lst[0])
    return lst


def get_attendance(dts: list[datetime]) -> tuple[list[float], list[float]]:
    now = datetime.now()
    this_year = now.year
    dts_prev = [d for d in dts if d.year < this_year]
    dts_this_year = [d for d in dts if d.year == this_year]

    days_prev_monthly: dict[int, int] = {}
    if dts_prev:
        days_prev_monthly = get_days_monthly(
            dts_prev[0].year, this_year - 1, dts_prev[0].month, 12
        )
    days_this_year_monthly = get_days_monthly(this_year, this_year)
    if dts_this_year:
        latest_this_year = dts_this_year[-1]
        elapsed_day = max(now.day, latest_this_year.day if latest_this_year.month == now.month else 0)
        days_this_year_monthly[now.month] = min(
            max(elapsed_day, 1), calendar.monthrange(this_year, now.month)[1]
        )

    prev_unique_by_month = groupby(dts_prev, lambda d: d.month)
    curr_unique_by_month = groupby(dts_this_year, lambda d: d.month)

    attendance_prev = []
    attendance_this_year = []
    for m in range(1, 13):
        if m in prev_unique_by_month and days_prev_monthly.get(m, 0) > 0:
            uniq_days = len({d.date() for d in prev_unique_by_month[m]})
            attendance_prev.append(min(uniq_days / days_prev_monthly[m] * 100, 100.0))
        else:
            attendance_prev.append(0.0)

        if m in curr_unique_by_month and days_this_year_monthly.get(m, 0) > 0:
            uniq_days = len({d.date() for d in curr_unique_by_month[m]})
            attendance_this_year.append(
                min(uniq_days / days_this_year_monthly[m] * 100, 100.0)
            )
        else:
            attendance_this_year.append(0.0)

    return attendance_prev, attendance_this_year


def get_days_monthly(
    year_start: int,
    year_end: int,
    month_start: Optional[int] = None,
    month_end: Optional[int] = None,
) -> dict[int, int]:
    days_monthly = {}
    for y in range(year_start, year_end + 1):
        for m in range(
            month_start if month_start and y == year_start else 1,
            (month_end if month_end and y == year_end else 12) + 1,
        ):
            days = calendar.monthrange(y, m)[1]
            if m in days_monthly:
                days_monthly[m] += days
            else:
                days_monthly[m] = days
    return days_monthly


def groupby(data: list[T], key_func: Callable[[T], K]) -> dict[K, list[T]]:
    grouped_data = {}
    for item in data:
        key = key_func(item)
        if key in grouped_data:
            grouped_data[key].append(item)
        else:
            grouped_data[key] = [item]
    return grouped_data


def get_running_data() -> (
    tuple[
        list[datetime], list[float], list[float], list[tuple[datetime, int]], list[int]
    ]
):
    data = []
    with open("running.csv") as file:
        for line in file:
            cols = line.rstrip().split(",")
            if cols[0] == "DT":
                continue
            dt = datetime.strptime(cols[0], "%Y-%m-%d %H:%M:%S")
            distance = float(cols[1])
            heart = int(cols[2]) if cols[2].isdecimal() else None
            # garmin数据中配速为整分整秒时，比如6:00，传过来的原始值竟然是5:60
            mins, secs = [int(i) for i in cols[3].split(":")]
            if secs == 60:
                mins = mins + 1
                secs = 0
            if distance <= 0.0:
                continue
            data.append((dt, distance, heart, mins * 60 + secs))
    data.sort(key=lambda t: t[0])
    acc = 0.0
    dts = []
    accs = []
    distances = []
    heart_records = []
    paces = []
    for dt, distance, heart, pace in data:
        acc += distance
        dts.append(dt)
        accs.append(acc)
        distances.append(distance)
        if heart is not None:
            heart_records.append((dt, heart))
        paces.append(pace)
    return dts, accs, distances, heart_records, paces


def sync_data(dt_str: str, distance_str: str, heart_str: str, pace_str: str) -> bool:
    dt_strs = dt_str.split(",")
    distances = distance_str.split(",")
    hearts = heart_str.split(",")
    paces = pace_str.split(",")
    n = len(dt_strs)
    if len(distances) != n:
        print("distance length not equal dt length")
        return False
    elif len(hearts) != n:
        print("heart rate length not equal dt length")
        return False
    elif len(paces) != n:
        print("pace length not equal dt length")
        return False
    dts, _, _, _, _ = get_running_data()
    if dts:
        latest = dts[-1]
        new_data = [
            (dt_str, distances[i], hearts[i], paces[i])
            for i, dt_str in enumerate(dt_strs)
            if datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S") > latest
        ]
        if new_data:
            with open("running.csv", "a") as f:
                for dt_str, distance, heart, pace in sorted(
                    new_data, key=lambda t: t[0]
                ):
                    f.write(f"{dt_str},{distance},{heart},{pace}\n")
        else:
            print("no new data")
            return False
    else:
        with open("running.csv", "a") as f:
            for i, dt_str in enumerate(dt_strs):
                f.write(f"{dt_str},{distances[i]},{hearts[i]},{paces[i]}\n")
    return True


if __name__ == "__main__":
    args = sys.argv
    if len(args) < 2:
        sys.exit(
            "args is not right, e.g. python main.py http 2022-01-02 12:00:21 140 4:56"
        )
    op = args[1]
    if op != "http" and op != "push":
        sys.exit("op must be http or push")
    if op == "http":
        if sync_data(args[2], args[3], args[4], args[5]):
            plot_running()
    elif op == "push":
        plot_running()
    else:
        sys.exit("args is not right, e.g. python main.py http 2022-01-02 12:00:21")
