"""Draw the first exploratory charts from the daily table.

Only summary values (medians and confidence intervals) are drawn, so the
figures can be public while the daily table stays local.

Usage:
  python src/eda.py --data data/daily_dataset.csv --out figures
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK_SOFT, GRID, BASELINE, GRAY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#a8a8a8"

# First school day with normal step counts during lessons. Before it, phones
# were collected at school, so weekday steps are too low to compare.
COMPARE_FROM = pd.Timestamp("2023-12-05")

STAGES = {
    "exam_year": "Exam prep year\n(Dec 2023 - Jun 2024)",
    "university": "University\n(since Sep 2024)",
}
PERIODS = {
    "term": "Term",
    "exams": "Final exams",
    "break": "Breaks",
    "summer": "Summer",
    "internship": "Internship",
}
OUTINGS = {
    "none": "Normal day",
    "kampus_ici_yakini": "Around campus",
    "sehir_ici_gezi": "Within Istanbul",
    "sehir_disi_gezi": "Another city",
    "yurt_disi_gezi": "Abroad",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK_SOFT,
        "axes.edgecolor": BASELINE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "figure.facecolor": "white",
        "savefig.dpi": 200,
    }
)


def median_ci(values, n_boot=5000, seed=210):
    """Median with a 95% bootstrap confidence interval."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boot = np.median(rng.choice(values, size=(n_boot, len(values))), axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return np.median(values), low, high


def summarise(groups):
    """{label: steps} -> table with n, median and confidence interval."""
    rows = []
    for label, steps in groups.items():
        median, low, high = median_ci(steps)
        rows.append({"group": label, "n": len(steps), "median": median, "low": low, "high": high})
    return pd.DataFrame(rows)


def new_figure(title, subtitle, size=(8, 4.8)):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(top=0.80, left=0.10, right=0.97, bottom=0.17)
    fig.text(0.02, 0.95, title, fontsize=14, fontweight="bold", va="center")
    fig.text(0.02, 0.885, subtitle, fontsize=10.5, color=INK_SOFT, va="center")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    return fig, ax


def draw_bars(ax, x, table, color, width=0.32, label=None):
    ax.bar(x, table["median"], width=width, color=color, label=label)
    errors = [table["median"] - table["low"], table["high"] - table["median"]]
    ax.errorbar(x, table["median"], yerr=errors, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
    for xi, median, high in zip(x, table["median"], table["high"]):
        ax.annotate(f"{median:,.0f}", (xi, high), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=10)


def save(fig, out, name):
    fig.savefig(out / name)
    plt.close(fig)


def plot_monthly(df, out):
    monthly = df.groupby(df["date"].dt.to_period("M")).agg(steps=("steps", "median"), days=("steps", "size"))
    monthly = monthly[monthly["days"] >= 15]["steps"]
    x = monthly.index.to_timestamp() + pd.Timedelta(days=14)
    early = x < pd.Timestamp("2023-12-01")

    fig, ax = new_figure("My daily steps rose after I started university",
                         "Median steps per day in each month")
    ax.plot(x[: early.sum() + 1], monthly[: early.sum() + 1], color=GRAY, linewidth=2)
    ax.plot(x[~early], monthly[~early], color=BLUE, linewidth=2)
    top = 7600
    ax.set_ylim(0, top)
    ax.set_xlim(df["date"].min(), df["date"].max() + pd.Timedelta(days=10))
    for day in ("2023-12-05", "2024-06-10", "2024-09-23"):
        ax.axvline(pd.Timestamp(day), color=BASELINE, linewidth=1)
    for day, text in [
        ("2021-08-20", "Phones collected at school,\nso school-day steps are too low"),
        ("2023-12-15", "Exam\nprep"),
        ("2024-10-05", "University"),
    ]:
        ax.text(pd.Timestamp(day), top * 0.98, text, va="top", fontsize=10, color=INK_SOFT)
    save(fig, out, "monthly_steps.png")
    return monthly


def plot_weekday_weekend(df, out):
    term = df[df["normal_day"] & df["academic_period"].eq("term") & (df["date"] >= COMPARE_FROM)]
    fig, ax = new_figure("At university I walk twice as much on weekdays as on weekends",
                         "Median steps on term days without an outing, with 95% confidence intervals")
    base = np.arange(len(STAGES))
    tables = []
    for shift, day_type, color in [(-0.18, "weekday", BLUE), (0.18, "weekend", ORANGE)]:
        part = term[term["day_type"].eq(day_type)]
        table = summarise({s: part.loc[part["life_stage"].eq(s), "steps"] for s in STAGES})
        draw_bars(ax, base + shift, table, color, label=day_type.capitalize())
        tables.append(table.assign(day_type=day_type))
    ax.set_xticks(base, STAGES.values())
    ax.set_ylim(0, 7000)
    ax.legend(frameon=False, loc="upper left", ncols=2)
    save(fig, out, "weekday_weekend.png")
    return pd.concat(tables)


def plot_periods(df, out):
    uni = df[df["normal_day"] & df["life_stage"].eq("university")]
    table = summarise({p: uni.loc[uni["academic_period"].eq(p), "steps"] for p in PERIODS})
    fig, ax = new_figure("At university I walk most during term",
                         "Median steps on days without an outing, with 95% confidence intervals")
    draw_bars(ax, np.arange(len(table)), table, BLUE)
    ax.set_xticks(np.arange(len(table)), [f"{PERIODS[g]}\n({n} days)" for g, n in zip(table["group"], table["n"])])
    ax.set_ylim(0, 5800)
    save(fig, out, "academic_periods.png")
    return table


def plot_outings(df, out):
    days = df[(df["date"] >= COMPARE_FROM) & ~df["trip_gap"]]
    table = summarise({o: days.loc[days["outing_type"].eq(o), "steps"] for o in OUTINGS})
    fig, ax = new_figure("Days abroad have by far the most steps",
                         "Median steps by type of day since December 2023, with 95% confidence intervals")
    draw_bars(ax, np.arange(len(table)), table, BLUE)
    ax.set_xticks(np.arange(len(table)), [f"{OUTINGS[g]}\n({n:,} days)" for g, n in zip(table["group"], table["n"])])
    ax.set_ylim(0, 23000)
    save(fig, out, "outing_types.png")
    return table


def plot_rain(df, out):
    term = df[df["normal_day"] & df["life_stage"].eq("university") & df["academic_period"].eq("term")]
    rainy = term["precip_mm"] >= 1
    fig, ax = new_figure("Rain shows no clear effect on my steps so far",
                         "Median steps on university term days without an outing, with 95% confidence intervals")
    base = np.arange(2)
    tables = []
    for shift, label, mask, color in [(-0.18, "Dry", ~rainy, AQUA), (0.18, "Rainy (1 mm or more)", rainy, VIOLET)]:
        table = summarise({d: term.loc[mask & term["day_type"].eq(d), "steps"] for d in ("weekday", "weekend")})
        draw_bars(ax, base + shift, table, color, label=label)
        tables.append(table.assign(weather=label))
    ax.set_xticks(base, ["Weekday", "Weekend"])
    ax.set_xlim(-0.8, 1.8)
    ax.set_ylim(0, 7000)
    ax.legend(frameon=False, loc="upper right", ncols=2)
    save(fig, out, "rain.png")
    return pd.concat(tables)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/daily_dataset.csv")
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.data, parse_dates=["date"])
    df["normal_day"] = df["outing_type"].eq("none") & ~df["trip_gap"]
    for plot in (plot_monthly, plot_weekday_weekend, plot_periods, plot_outings, plot_rain):
        print(f"\n{plot.__name__}")
        print(plot(df, out).round().to_string())


if __name__ == "__main__":
    main()
