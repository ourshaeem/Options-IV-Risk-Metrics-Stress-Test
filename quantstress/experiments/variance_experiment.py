"""Stress Test 2 - catastrophic cancellation in the sample variance (slides 6-7).

  * float64 sweep: data N(offset, 1) for offsets 10 ... 1e9
  * float32 at S&P-500-scale price levels ($100 ... $10,000)
  * summation drift: a float32 running sum of 2 million prices (Kahan vs recursive)

Ground truth is the *exact* sample variance of the numbers actually stored
(integer arithmetic, see variance.exact_variance), so every error reported
here is the algorithm's own error, not data-representation error.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .. import plotting as P
from ..variance import (exact_sum, exact_variance, kahan_sum_checkpoints, naive_variance,
                        recursive_sum_checkpoints, two_pass_kahan_variance, welford_variance)
from .common import FIGURES, RESULTS, md_table, sci, write_csv, write_text

N, SEED = 10_000, 30100
OFFSETS = 10.0 ** np.arange(1.0, 9.01, 0.5)        # 10, 31.6, 100, ..., 1e9
TABLE_OFFSETS = (1e4, 1e6, 1e8, 1e9)
F32_LEVELS = (100, 1_000, 5_000, 10_000)            # S&P-500-scale price levels in USD
DRIFT_N, DRIFT_PRICE, DRIFT_SD = 2_000_000, 580.0, 2.0
U64 = np.finfo(np.float64).eps / 2                  # unit roundoff, float64: 1.1e-16
U32 = np.finfo(np.float32).eps / 2                  # unit roundoff, float32: 6.0e-8
ALGORITHMS = (("naive", naive_variance), ("welford", welford_variance),
              ("two_pass", two_pass_kahan_variance))
LABELS = {"naive": "Naive one-pass", "welford": "Welford online", "two_pass": "Two-pass + Kahan"}
FLOOR = 1e-17


def rel_err(value, exact: float) -> float:
    # float() first: under NumPy 2 promotion rules (NEP 50) float32 - float
    # is computed in float32, which would round the error itself away
    return abs(float(value) - exact) / exact


def condition_number(x, exact_var: float) -> float:
    """Condition number of the variance problem (Chan & Lewis 1979):
    kappa = ||x||_2 / sqrt((n - 1) s^2)  ~  |mean| / std."""
    sum_sq = exact_sum(np.asarray(x, dtype=np.float64) ** 2)
    return float(np.sqrt(sum_sq / ((x.size - 1) * exact_var)))


def granularity(x) -> float:
    """Spacing of the values the naive formula can return:
    ulp(sum x^2) / (n - 1)."""
    return float(np.spacing(np.sum(x * x))) / (x.size - 1)


def _evaluate(x) -> dict:
    exact = exact_variance(x)
    row = {"exact": exact, "granularity": granularity(x)}
    for name, fn in ALGORITHMS:
        value = fn(x)
        row[name], row[name + "_err"] = float(value), rel_err(value, exact)
    return row


def offset_sweep(z):
    rows = []
    for offset in OFFSETS:
        x = offset + z
        row = {"offset": float(offset), **_evaluate(x)}
        row["kappa"] = condition_number(x, row["exact"])
        row["np_var_err"] = rel_err(np.var(x, ddof=1), row["exact"])
        rows.append(row)
    return rows


def float32_levels(z):
    rows = []
    for level in F32_LEVELS:
        x = (level + z).astype(np.float32)
        row = {"level": level, **_evaluate(x)}
        with np.errstate(invalid="ignore"):
            row["naive_vol"] = float(np.sqrt(np.float32(row["naive"])))   # NaN if s^2 < 0
        rows.append(row)
    return rows


def summation_drift():
    z = np.random.default_rng(SEED).standard_normal(DRIFT_N)
    prices = (DRIFT_PRICE + DRIFT_SD * z).astype(np.float32)
    decades = [100, 1_000, 10_000, 100_000, 250_000, 500_000, 1_000_000, DRIFT_N]
    checkpoints = np.unique(np.concatenate([
        np.round(np.logspace(2, np.log10(DRIFT_N), 40)).astype(int), decades]))
    exact = np.array([exact_sum(prices[:n]) for n in checkpoints])
    sums = {
        "recursive": recursive_sum_checkpoints(prices, checkpoints),
        "pairwise": np.array([np.sum(prices[:n]) for n in checkpoints]),
        "kahan": kahan_sum_checkpoints(prices, checkpoints),
    }
    errors = {k: np.abs(np.asarray(v, dtype=np.float64) - exact) / exact for k, v in sums.items()}
    return checkpoints, errors


# --------------------------------------------------------------------------- figures
def plot_variance(sweep, f32, path):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})

    # left: float64 relative error vs offset
    P.style_axes(ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    off = np.array([r["offset"] for r in sweep])
    kappa = np.array([r["kappa"] for r in sweep])
    ax.set_xlim(6, 1.6e9)
    ax.set_ylim(FLOOR / 3, 3e3)
    for name, color, marker in (("naive", P.NAIVE, "o"), ("welford", P.FIX, "s"),
                                ("two_pass", P.BASELINE, "^")):
        err = np.maximum([r[name + "_err"] for r in sweep], FLOOR)
        label = LABELS[name] + (" (on the floor: error = 0)" if name == "two_pass" else "")
        P.series(ax, off, err, color, label, marker=marker)
    for curve, text in ((U64 * kappa ** 2, r"$u\,\kappa^2$ (naive prediction)"),
                        (U64 * kappa, r"$u\,\kappa$")):
        keep = curve < 2e3
        ax.plot(off[keep], curve[keep], color=P.INK2, lw=1.0, ls=(0, (6, 4)), zorder=2)
        ax.annotate(text, xy=(off[keep][-1], curve[keep][-1]), xytext=(-4, 4),
                    textcoords="offset points", ha="right", va="bottom", fontsize=8.5, color=P.INK2)
    P.reference_line(ax, 1.0, "100% error: no correct digits", x_text=8, ha="left")
    P.reference_line(ax, U64, "unit roundoff u = 1.1e-16", x_text=1.2e3, ha="left")
    zero = next(r for r in sweep if r["naive"] == 0.0)
    ax.annotate("naive returns 0.0", xy=(zero["offset"], 1.0), xytext=(1.2e6, 2e1),
                fontsize=8.5, color=P.INK, ha="right",
                arrowprops=dict(arrowstyle="-", color=P.INK2, lw=0.7, shrinkB=4))
    ax.set_xlabel(r"mean offset of the data  (x = offset + N(0, 1), n = 10,000)")
    ax.set_ylabel(r"relative error  |s$^2$ $-$ s$^2_{exact}$| / s$^2_{exact}$")
    ax.set_title("float64: relative error vs. offset")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.80))

    # right: float32 computed variance by price level (grouped bars)
    P.style_axes(bx, grid_axis="y")
    levels = [r["level"] for r in f32]
    true_var = f32[0]["exact"]
    xs = np.arange(len(levels))
    width, gap = 0.30, 0.02
    lows = min(r["naive"] for r in f32)
    bx.set_xlim(-0.6, len(levels) - 0.4)
    bx.set_ylim(min(lows * 1.25, -1.0), 5.0)
    bx.axhline(0, color=P.AXIS, lw=0.8, zorder=2)
    for i, r in enumerate(f32):
        P.rounded_bar(bx, xs[i] - width - gap / 2, width, r["naive"], P.NAIVE)
        P.rounded_bar(bx, xs[i] + gap / 2, width, r["welford"], P.FIX)
        if r["naive_err"] < 0.5:      # label selectively: only the bars that went wrong
            continue
        va = "bottom" if r["naive"] >= 0 else "top"
        bx.annotate(f"{r['naive']:.4g}", xy=(xs[i] - width / 2 - gap / 2, r["naive"]),
                    xytext=(0, 3 if va == "bottom" else -3), textcoords="offset points",
                    ha="center", va=va, fontsize=8.5, color=P.INK)
    last = f32[-1]
    bx.annotate(f"{last['welford']:.5f}", xy=(xs[-1] + width / 2 + gap / 2, last["welford"]),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                fontsize=8.5, color=P.INK)
    bx.axhline(true_var, color=P.INK2, lw=1.1, ls=(0, (6, 4)), zorder=4)
    bx.annotate(rf"exact s$^2$ = {true_var:.4f}", xy=(-0.55, true_var), xytext=(0, 3),
                textcoords="offset points", ha="left", va="bottom", fontsize=8.5, color=P.INK2)
    neg = next((r for r in f32 if r["naive"] < 0), None)
    if neg is not None:
        k = levels.index(neg["level"])
        bx.annotate("negative variance:\nvolatility = sqrt(s$^2$) = NaN",
                    xy=(xs[k] - width - gap / 2, neg["naive"] / 2),
                    xytext=(xs[k] - 0.55, neg["naive"] / 2), ha="right", va="center",
                    fontsize=8.5, color=P.INK,
                    arrowprops=dict(arrowstyle="-", color=P.INK2, lw=0.7, relpos=(1, 0.5),
                                    shrinkA=3, shrinkB=2))
    bx.set_xticks(xs, [rf"\${lvl:,}" for lvl in levels])
    bx.tick_params(axis="x", length=0)
    bx.set_xlabel("price level of the series (float32 data, n = 10,000)")
    bx.set_ylabel(r"computed sample variance s$^2$")
    bx.set_title("float32: computed variance by price level")
    handles = [plt.Rectangle((0, 0), 1, 1, color=P.NAIVE), plt.Rectangle((0, 0), 1, 1, color=P.FIX)]
    bx.legend(handles, ["Naive one-pass (float32)", "Welford online (float32)"], loc="lower left")
    fig.tight_layout(w_pad=3)
    return P.save(fig, path)


def plot_drift(checkpoints, errors, path):
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    P.style_axes(ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    floor = 1e-10
    for name, color, marker, label in (
            ("recursive", P.NAIVE, "o", "Recursive running sum (np.cumsum)"),
            ("pairwise", P.BASELINE, "^", "Pairwise sum (np.sum)"),
            ("kahan", P.FIX, "s", "Kahan compensated sum")):
        P.series(ax, checkpoints, np.maximum(errors[name], floor), color, label, marker=marker,
                 markersize=5)
    ax.set_ylim(floor / 2, 3e-2)
    ax.set_xlim(70, 3e6)
    P.reference_line(ax, U32, "float32 unit roundoff u = 6.0e-8", dy=7)
    jump = int(np.searchsorted(checkpoints, 250_000))   # where the systematic bias kicks in
    ax.annotate(r"systematic drift: once ulp(sum) $\geq$ 16 (n $\approx$ 2.3$\times$10$^5$),"
                "\n"
                r"every $\approx$\$580 price is added as \$576"
                "\n"
                r"(bias $-$0.7% per addition)",
                xy=(checkpoints[jump], errors["recursive"][jump]), xytext=(1.5e3, 1.2e-4),
                fontsize=8.5, color=P.INK, va="center",
                arrowprops=dict(arrowstyle="-", color=P.INK2, lw=0.7, relpos=(1, 0.5), shrinkB=4))
    ax.set_xlabel("number of prices summed  n")
    ax.set_ylabel("relative error of the sum")
    ax.set_title("float32 running sum of SPY-like prices (\\$580 $\\pm$ \\$2)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return P.save(fig, path)


# --------------------------------------------------------------------------- driver
def run() -> dict:
    P.use_report_style()
    z = np.random.default_rng(SEED).standard_normal(N)
    sweep = offset_sweep(z)
    f32 = float32_levels(z)
    checkpoints, drift = summation_drift()

    def digits(err):
        return "16+" if err == 0 else f"{max(0.0, -np.log10(err)):.1f}"

    t64 = []
    for r in sweep:
        if r["offset"] in TABLE_OFFSETS:
            t64.append([f"1e{int(np.log10(r['offset']))}", f"{r['kappa']:.3g}",
                        f"{r['naive']:.6g} ({sci(r['naive_err'], 1)})",
                        f"{r['welford']:.6g} ({sci(r['welford_err'], 1)})",
                        f"{r['two_pass']:.6g} ({sci(r['two_pass_err'], 1)})",
                        digits(r["naive_err"]),
                        f"{max(0.0, np.log10(1 / U64) - 2 * np.log10(r['kappa'])):.1f}",
                        f"{r['granularity']:.3g}"])
    t32 = [[f"${r['level']:,}", f"{r['exact']:.6f}",
            f"{r['naive']:.4f} ({sci(r['naive_err'], 1)})",
            "NaN" if np.isnan(r["naive_vol"]) else f"{r['naive_vol']:.4f}",
            f"{r['welford']:.6f} ({sci(r['welford_err'], 1)})",
            f"{r['two_pass']:.6f} ({sci(r['two_pass_err'], 1)})",
            f"{r['granularity']:.4g}"] for r in f32]
    drift_rows = [[f"{n:,}", sci(drift["recursive"][i]), sci(drift["pairwise"][i]),
                   sci(drift["kahan"][i])]
                  for i, n in enumerate(checkpoints)
                  if n in (100, 1_000, 10_000, 100_000, 250_000, 500_000, 1_000_000, DRIFT_N)]

    fig3 = plot_variance(sweep, f32, FIGURES / "fig3_variance_cancellation.png")
    fig4 = plot_drift(checkpoints, drift, FIGURES / "fig4_summation_drift.png")

    true_var_z = exact_variance(z)
    report = "\n\n".join([
        "# Stress Test 2 - Catastrophic cancellation in the sample variance",
        f"Data: z ~ N(0, 1), n = {N:,}, seed {SEED}; exact sample variance of z = {true_var_z:.6f}. "
        "Each cell shows the computed s^2 and, in brackets, its relative error against the exact "
        "variance of the stored data (exact integer arithmetic).",
        "## Table 3 - float64, data = offset + z",
        md_table(["Offset", "kappa", "Naive one-pass", "Welford", "Two-pass + Kahan",
                  "Naive correct digits", "Predicted 15.95 - 2 log10(kappa)", "Naive granularity"],
                 t64),
        f"np.var(x, ddof=1) (NumPy's own two-pass algorithm) has a worst relative error of "
        f"{sci(max(r['np_var_err'] for r in sweep), 1)} over the whole sweep.",
        "## Table 4 - float32 at S&P-500-scale price levels",
        md_table(["Level", "Exact s^2", "Naive (float32)", "Naive volatility sqrt(s^2)",
                  "Welford (float32)", "Two-pass + Kahan (float32)", "Naive granularity"], t32),
        f"## Table 5 - float32 running sum of {DRIFT_N:,} prices (${DRIFT_PRICE:g} +- ${DRIFT_SD:g})",
        f"Relative error of the sum; float32 unit roundoff u = {U32:.3g}.",
        md_table(["n", "Recursive (np.cumsum)", "Pairwise (np.sum)", "Kahan"], drift_rows),
        f"Figures: `{fig3.relative_to(FIGURES.parent)}`, `{fig4.relative_to(FIGURES.parent)}`",
    ])
    write_text(RESULTS / "stress_test_2_variance.md", report)
    write_csv(RESULTS / "stress_test_2_variance_float64.csv",
              ["offset", "kappa", "exact", "naive", "naive_rel_err", "welford", "welford_rel_err",
               "two_pass_kahan", "two_pass_rel_err", "np_var_rel_err", "naive_granularity"],
              [[r["offset"], r["kappa"], r["exact"], r["naive"], r["naive_err"], r["welford"],
                r["welford_err"], r["two_pass"], r["two_pass_err"], r["np_var_err"], r["granularity"]]
               for r in sweep])
    write_csv(RESULTS / "stress_test_2_variance_float32.csv",
              ["level", "exact", "naive", "naive_rel_err", "naive_volatility", "welford",
               "welford_rel_err", "two_pass_kahan", "two_pass_rel_err", "naive_granularity"],
              [[r["level"], r["exact"], r["naive"], r["naive_err"], r["naive_vol"], r["welford"],
                r["welford_err"], r["two_pass"], r["two_pass_err"], r["granularity"]] for r in f32])
    print(report, "\n")

    by_off = {r["offset"]: r for r in sweep}
    lv = {r["level"]: r for r in f32}
    return {
        "true_var": true_var_z,
        "naive_f64_1e8": by_off[1e8]["naive"], "naive_f64_1e8_err": by_off[1e8]["naive_err"],
        "naive_f64_1e9": by_off[1e9]["naive"],
        "welford_f64_worst_err": max(r["welford_err"] for r in sweep),
        "two_pass_f64_worst_err": max(r["two_pass_err"] for r in sweep),
        "naive_f32_5000": lv[5_000]["naive"], "naive_f32_10000": lv[10_000]["naive"],
        "welford_f32_10000": lv[10_000]["welford"],
        "welford_f32_10000_err": lv[10_000]["welford_err"],
        "drift_recursive_worst": float(np.max(drift["recursive"])),
        "drift_kahan_worst": float(np.max(drift["kahan"])),
    }
