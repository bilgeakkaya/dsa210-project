"""Test the three hypotheses about daily steps.

H1  At university, steps differ between weekdays and weekends.
H2  Steps are higher on outing days than on normal days.
H3  Steps are lower on rainy days than on dry days.

Step counts are skewed, so all tests are rank based. The three main p-values
are corrected with Holm's method. Each hypothesis also gets follow-up checks
that ask whether the main result could come from something else.

Usage:
  python src/hypothesis_tests.py --data data/daily_dataset.csv --out figures
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from eda import BASELINE, BLUE, COMPARE_FROM, INK, INK_SOFT, new_figure, save

ALPHA = 0.05
RAINY_MM = 1
N_PERMUTATIONS = 10_000
N_BOOTSTRAP = 5_000
SEED = 210


def load(path):
    df = pd.read_csv(path, parse_dates=["date"])
    df["normal_day"] = df["outing_type"].eq("none") & ~df["trip_gap"]
    df["week"] = df["date"].dt.to_period("W-SUN").dt.start_time
    df["rainy"] = df["precip_mm"] >= RAINY_MM
    df["weekday_flag"] = df["day_type"].eq("weekday")
    # Consecutive days in the same period share an id, so each semester has its own.
    new_period = (df["academic_period"] != df["academic_period"].shift()) | (
        df["life_stage"] != df["life_stage"].shift()
    )
    df["period_id"] = new_period.cumsum()
    return df


def mann_whitney(df, flag, alternative):
    """Mann-Whitney U test. Also returns P(flagged day > other day), ties as half."""
    a, b = df.loc[df[flag], "steps"], df.loc[~df[flag], "steps"]
    u, p = stats.mannwhitneyu(a, b, alternative=alternative)
    return p, u / (len(a) * len(b))


def stratified_permutation(df, flag, strata, alternative):
    """Compare flagged and other days only within the same stratum.

    Steps are ranked inside each stratum and the flag is shuffled inside each
    stratum, so differences between strata cannot create an effect.
    Strata without both kinds of day carry no information and are dropped.
    """
    both = df.groupby(strata)[flag].transform("nunique").eq(2)
    df = df[both]
    rng = np.random.default_rng(SEED)
    observed, shuffled = 0.0, np.zeros(N_PERMUTATIONS)
    for _, g in df.groupby(strata):
        # Dividing by n + 1 is the van Elteren weighting for strata of unequal size.
        ranks = stats.rankdata(g["steps"]) / (len(g) + 1)
        ranks = ranks - ranks.mean()
        flags = g[flag].to_numpy()
        observed += ranks[flags].sum()
        order = rng.permuted(np.tile(ranks, (N_PERMUTATIONS, 1)), axis=1)
        shuffled += order[:, : flags.sum()].sum(axis=1)
    if alternative == "less":
        extreme = shuffled <= observed + 1e-9
    elif alternative == "greater":
        extreme = shuffled >= observed - 1e-9
    else:
        extreme = np.abs(shuffled) >= abs(observed) - 1e-9
    return (extreme.sum() + 1) / (N_PERMUTATIONS + 1), len(df), int(df[flag].sum())


def median_difference(steps, flag, group=None):
    """Median of flagged days minus median of other days.

    With a group, the difference is taken inside each group and averaged with
    the group sizes as weights.
    """
    if group is None:
        return np.median(steps[flag]) - np.median(steps[~flag])
    total = 0.0
    for value in np.unique(group):
        inside = group == value
        total += inside.mean() * median_difference(steps[inside], flag[inside])
    return total


def difference_ci(df, flag, group=None):
    """95% bootstrap interval that resamples whole weeks, since nearby days are alike."""
    steps, flags = df["steps"].to_numpy(float), df[flag].to_numpy()
    groups = df[group].to_numpy() if group else None
    weeks = [np.flatnonzero(df["week"].to_numpy() == w) for w in df["week"].unique()]
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOTSTRAP):
        rows = np.concatenate([weeks[i] for i in rng.integers(len(weeks), size=len(weeks))])
        boot.append(median_difference(steps[rows], flags[rows], None if groups is None else groups[rows]))
    low, high = np.percentile(boot, [2.5, 97.5])
    return median_difference(steps, flags, groups), low, high


def holm(p_values):
    """Holm-adjusted p-values, in the original order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    result = np.empty(len(p))
    result[order] = np.minimum(adjusted, 1)
    return result


def describe(name, df, flag, p, group=None):
    diff, low, high = difference_ci(df, flag, group)
    a, b = df.loc[df[flag], "steps"], df.loc[~df[flag], "steps"]
    return {"test": name, "n_a": len(a), "n_b": len(b), "median_a": a.median(), "median_b": b.median(),
            "difference": diff, "low": low, "high": high,
            "prob_a_higher": mann_whitney(df, flag, "two-sided")[1], "p": p}


def test_weekday(df):
    """H1, two-sided: university term days without an outing."""
    term = df[df["normal_day"] & df["life_stage"].eq("university") & df["academic_period"].eq("term")]
    p, _ = mann_whitney(term, "weekday_flag", "two-sided")
    main = describe("H1 weekday vs weekend", term, "weekday_flag", p)

    weekly = term.pivot_table(index="week", columns="weekday_flag", values="steps", aggfunc="median").dropna()
    paired = stats.wilcoxon(weekly[True], weekly[False])
    checks = [f"same-week pairs: {len(weekly)} weeks, weekdays higher in {(weekly[True] > weekly[False]).sum()}, "
              f"Wilcoxon signed-rank p = {paired.pvalue:.2g}"]
    p, _ = mann_whitney(term[~term["public_holiday"]], "weekday_flag", "two-sided")
    checks.append(f"without public holidays: p = {p:.2g}")
    return main, checks


def test_outings(df):
    """H2, one-sided: all days since December 2023, without unlogged trip days."""
    days = df[(df["date"] >= COMPARE_FROM) & ~df["trip_gap"]]
    p, _ = mann_whitney(days, "is_outing", "greater")
    main = describe("H2 outing vs normal day", days, "is_outing", p)

    p, n, k = stratified_permutation(days, "is_outing", ["period_id", "day_type"], "greater")
    checks = [f"same period and day type only ({k} outing days, {n - k} normal days): permutation p = {p:.2g}"]
    home = days[~days["outing_type"].eq("yurt_disi_gezi")]
    p, prob = mann_whitney(home, "is_outing", "greater")
    checks.append(f"without days abroad ({home['is_outing'].sum()} outing days, median "
                  f"{home.loc[home['is_outing'], 'steps'].median():,.0f}): p = {p:.2g}, P(higher) = {prob:.2f}")
    return main, checks


def test_rain(df):
    """H3, one-sided: university term days without an outing.

    Rain fell on a larger share of weekends than weekdays in this sample, and
    weekends have fewer steps anyway. The main test therefore compares days
    only within the same semester and day type.
    """
    term = df[df["normal_day"] & df["life_stage"].eq("university") & df["academic_period"].eq("term")]
    p, _, _ = stratified_permutation(term, "rainy", ["period_id", "day_type"], "less")
    main = describe("H3 rainy vs dry day", term, "rainy", p, group="day_type")

    share = term.groupby("day_type")["rainy"].mean()
    checks = [f"share of rainy days: weekday {share['weekday']:.0%}, weekend {share['weekend']:.0%}"]
    p, _ = mann_whitney(term, "rainy", "less")
    checks.append(f"plain Mann-Whitney, mixing weekdays and weekends: p = {p:.2g}")
    for day_type, part in term.groupby("day_type"):
        p, _ = mann_whitney(part, "rainy", "less")
        checks.append(f"{day_type}s only: p = {p:.2g}")
    for limit in (5, 10):
        heavy = term.assign(rainy=term["precip_mm"] >= limit)
        p, _, k = stratified_permutation(heavy, "rainy", ["period_id", "day_type"], "less")
        checks.append(f"rainy means {limit} mm or more ({k} days): p = {p:.2g}")
    return main, checks


def plot_differences(table, out):
    fig, ax = new_figure("I walk more on weekdays and outing days, rain is unclear",
                         "Difference in median daily steps, with 95% confidence intervals", size=(8, 4.2))
    fig.subplots_adjust(left=0.27, bottom=0.13)
    y = np.arange(len(table))[::-1]
    errors = [table["difference"] - table["low"], table["high"] - table["difference"]]
    ax.errorbar(table["difference"], y, xerr=errors, fmt="o", color=BLUE, markersize=9, elinewidth=2, capsize=0)
    for yi, row in zip(y, table.itertuples()):
        near_zero = abs(row.difference) < 400  # keep the label off the zero line
        ax.annotate(f"{row.difference:+,.0f}", (row.difference, yi), xytext=(-4 if near_zero else 0, 10),
                    textcoords="offset points", ha="right" if near_zero else "center", color=INK)
    ax.axvline(0, color=INK_SOFT, linewidth=1)
    ax.set_yticks(y, ["Weekday vs weekend\n(university term)", "Outing vs normal day", "Rainy vs dry day\n(university term)"])
    ax.set_ylim(-0.6, len(table) - 0.4)
    ax.grid(False)
    ax.grid(True, axis="x")
    ax.spines["bottom"].set_color(BASELINE)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+,.0f}" if v else "0")
    save(fig, out, "hypothesis_tests.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/daily_dataset.csv")
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load(a.data)
    results = [test(df) for test in (test_weekday, test_outings, test_rain)]
    table = pd.DataFrame([main for main, _ in results])
    table["p_holm"] = holm(table["p"])
    table["reject_h0"] = table["p_holm"] < ALPHA
    plot_differences(table, out)

    for (_, checks), row in zip(results, table.to_dict("records")):
        print(f"\n{row['test']}")
        print(f"  days: {row['n_a']} vs {row['n_b']}, medians: {row['median_a']:,.0f} vs {row['median_b']:,.0f}")
        print(f"  difference: {row['difference']:+,.0f} (95% CI {row['low']:+,.0f} to {row['high']:+,.0f})")
        print(f"  P(first group higher): {row['prob_a_higher']:.2f}")
        print(f"  p = {row['p']:.2g}, Holm p = {row['p_holm']:.2g}, reject H0: {row['reject_h0']}")
        for check in checks:
            print(f"  check: {check}")


if __name__ == "__main__":
    main()
