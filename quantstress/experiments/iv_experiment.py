"""Stress Test 1 - Black-Scholes implied volatility (slides 3-5).

  * Regime A (ATM call) and Regime B (deep OTM call) with all four solvers
  * the IEEE 754 view of the failure: exceptions trapped, and where
    exp(-d1^2/2) becomes subnormal and then exactly zero
  * a synthetic SPY option chain (calm and stressed market) to count how
    often each solver fails silently
"""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .. import plotting as P
from ..black_scholes import bs_call, bs_vega, call_price_bounds, d1_d2, float_class
from ..iv_solvers import TOL, VEGA_MIN, bisection_iv, brent_iv, hybrid_iv, newton_iv
from .common import FIGURES, RESULTS, md_table, sci, write_csv, write_text


@dataclass(frozen=True)
class Regime:
    label: str
    S: float
    K: float
    days: int
    r: float
    sigma_true: float
    sigma0: float

    @property
    def T(self) -> float:
        return self.days / 365.0


REGIMES = (
    Regime("A: ATM call", S=580.0, K=580.0, days=30, r=0.045, sigma_true=0.18, sigma0=0.50),
    Regime("B: deep OTM call", S=580.0, K=720.0, days=14, r=0.045, sigma_true=0.42, sigma0=0.15),
)

# Synthetic SPY option chain: 25 strikes x 14 expiries, every solver seeded with sigma0 = 15 %
CHAIN_S, CHAIN_R, CHAIN_SIGMA0 = 580.0, 0.045, 0.15
CHAIN_MONEYNESS = np.round(np.arange(0.70, 1.3001, 0.025), 3)   # K / S
CHAIN_DAYS = (1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90, 180, 365)
MIN_TIME_VALUE = 0.005   # quotes are in cents: below half a cent sigma is not identifiable
MARKETS = {              # implied-volatility smile as a function of log-moneyness k = ln(K/S)
    "calm (ATM IV 18%)": lambda k: 0.18 - 0.20 * k + 0.50 * k * k,
    "stressed (ATM IV 40%)": lambda k: 0.40 - 0.30 * k + 0.60 * k * k,
}
UNQUOTED, OK, DIVERGED, MAX_ITER, BAD_ROOT = range(5)
FLOOR = 1e-17            # where exact zeros are drawn on log axes


# --------------------------------------------------------------------------- experiments
def solve_regime(reg: Regime):
    C_mkt = float(bs_call(reg.S, reg.K, reg.r, reg.T, reg.sigma_true))
    args = (C_mkt, reg.S, reg.K, reg.r, reg.T)
    return C_mkt, [bisection_iv(*args), newton_iv(*args, reg.sigma0),
                   hybrid_iv(*args, reg.sigma0), brent_iv(*args)]


def trapped_newton(reg: Regime) -> str:
    """Re-run the failing Newton solve with IEEE exceptions trapped."""
    C_mkt = float(bs_call(reg.S, reg.K, reg.r, reg.T, reg.sigma_true))
    try:
        newton_iv(C_mkt, reg.S, reg.K, reg.r, reg.T, reg.sigma0,
                  fp_errors="raise")
    except FloatingPointError as exc:
        return f"FloatingPointError: {exc}"
    return "no floating-point exception raised"


def underflow_rows():
    rows = []
    with np.errstate(under="ignore"):
        for d1 in (10.0, 20.0, 30.0, 37.0, 37.64, 37.65, 38.0, 38.6, 38.61,
                   40.0):
            value = np.exp(-0.5 * d1 * d1)
            rows.append((f"{d1:g}", f"{value:.4g}", float_class(value)))
    return rows


def _classify(res) -> int:
    if res.status == "converged":
        return OK if res.sigma > 0 else BAD_ROOT
    return DIVERGED if res.status == "diverged" else MAX_ITER


def chain_sweep(smile):
    shape = (len(CHAIN_DAYS), len(CHAIN_MONEYNESS))
    grids = {"newton": np.full(shape, UNQUOTED), "hybrid": np.full(shape, UNQUOTED)}
    iters = {"newton": [], "hybrid": []}
    fwd_err = {"newton": [], "hybrid": []}
    for i, days in enumerate(CHAIN_DAYS):
        T = days / 365.0
        for j, m in enumerate(CHAIN_MONEYNESS):
            K = float(m * CHAIN_S)
            sigma_true = smile(np.log(m))
            C_mkt = float(bs_call(CHAIN_S, K, CHAIN_R, T, sigma_true))
            if C_mkt - call_price_bounds(CHAIN_S, K, CHAIN_R, T)[0] < MIN_TIME_VALUE:
                continue                                   # no information about sigma
            args = (C_mkt, CHAIN_S, K, CHAIN_R, T, CHAIN_SIGMA0)
            for name, solver in (("newton", newton_iv), ("hybrid", hybrid_iv)):
                res = solver(*args)
                grids[name][i, j] = _classify(res)
                if grids[name][i, j] == OK:
                    iters[name].append(res.iterations)
                    fwd_err[name].append(abs(float(res.sigma) - sigma_true))
    quoted = int(np.sum(grids["newton"] != UNQUOTED))
    out = {"quoted": quoted, "grids": grids}
    for name in ("newton", "hybrid"):
        g = grids[name]
        out[name] = {
            "converged": int(np.sum(g == OK)),
            "diverged": int(np.sum(g == DIVERGED)),
            "max_iter": int(np.sum(g == MAX_ITER)),
            "bad_root": int(np.sum(g == BAD_ROOT)),
            "failures": int(np.sum((g != OK) & (g != UNQUOTED))),
            "median_iters": float(np.median(iters[name])) if iters[name] else float("nan"),
            "max_iters": int(max(iters[name])) if iters[name] else 0,
            "max_sigma_err": float(max(fwd_err[name])) if fwd_err[name] else float("nan"),
        }
    return out


# --------------------------------------------------------------------------- figures
def _history(res):
    n, err = (np.asarray(v, dtype=float) for v in zip(*res.history))
    return n, err


def _tex_sci(x: float, digits: int = 1) -> str:
    """1.337e-10 -> '1.34\\times10^{-10}' for use inside $...$."""
    mantissa, exponent = f"{x:.{digits}e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}"


def plot_convergence(solved, path):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), sharey=True)
    for ax, (reg, C_mkt, results) in zip(axes, solved):
        bis, newt, hyb, _ = results
        P.style_axes(ax)
        ax.set_yscale("log")
        n, e = _history(bis)
        P.series(ax, n, np.maximum(e, FLOOR), P.BASELINE, "Bisection on [1e-5, 5]",
                 marker="o", markevery=3)
        n, e = _history(newt)
        ok = np.isfinite(e)
        P.series(ax, n[ok], np.maximum(e[ok], FLOOR), P.NAIVE, "Newton-Raphson (unguarded)",
                 marker="o", zorder=4, **({"markersize": 9} if newt.converged else {}))
        n, e = _history(hyb)
        P.series(ax, n, np.maximum(e, FLOOR), P.FIX, "Hybrid Newton-bisection",
                 marker="s", zorder=5)
        ax.set_ylim(FLOOR / 3, 3e4)
        ax.set_xlim(-1.5, max(len(bis.history), 10) + 2)
        P.reference_line(ax, TOL, "tolerance 1e-12", x_text=24, ha="left")
        ax.set_xlabel("iteration n")
        ax.set_title(f"Regime {reg.label}\n"
                     rf"K = \${reg.K:.0f},  T = {reg.days} d,  $\sigma_{{true}}$ = {reg.sigma_true:.0%},"
                     rf"  $\sigma_0$ = {reg.sigma0:.0%}", fontsize=10.5)
        ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1, 1e4])

        leader = dict(arrowstyle="-", color=P.INK2, lw=0.7, shrinkA=2, shrinkB=4)
        if newt.converged:   # Regime A: Newton and hybrid take identical steps
            ax.annotate("Newton and hybrid coincide:\nevery Newton step was accepted",
                        xy=(2, newt.history[2][1]), xytext=(7, 1e-8), va="center",
                        fontsize=8.5, color=P.INK2, arrowprops=leader)
            ax.annotate("residual = 0.0 exactly (drawn at the floor)", xy=(3, FLOOR),
                        xytext=(7, 4e-16), va="center", fontsize=8.5, color=P.INK2,
                        arrowprops=leader)
        else:                # Regime B: Newton blows up
            vega0 = float(bs_vega(reg.S, reg.K, reg.r, reg.T, reg.sigma0))
            sigma1 = reg.sigma0 + newt.history[0][1] / vega0   # f(sigma0) < 0: step is +|f|/vega
            ax.annotate(rf"$\nu(\sigma_0) = {_tex_sci(vega0, 2)}$  $\Rightarrow$  "
                        rf"$\sigma_1 = {_tex_sci(sigma1, 1)}$",
                        xy=(1, newt.history[1][1]), xytext=(9, 4e2), va="center",
                        fontsize=8.5, color=P.INK2, arrowprops=leader)
            ax.plot([2], [1.2e4], marker="X", markersize=10, color=P.CRITICAL,
                    markeredgecolor="white", markeredgewidth=1.2, zorder=6, clip_on=False)
            ax.annotate(r"n = 2:  $\sigma_2 = -\infty$,  residual = NaN", xy=(2, 1.2e4),
                        xytext=(9, 1.2e4), va="center", fontsize=8.5, color=P.INK,
                        arrowprops=leader)
            ax.annotate(rf"n = 1: bisection step ($\nu < 10^{{-7}}$ guard)",
                        xy=(1, hyb.history[1][1]), xytext=(9, 1.2e1), va="center",
                        fontsize=8.5, color=P.INK2, arrowprops=leader)
    axes[0].set_ylabel(r"|C$_{BS}$($\sigma_n$) $-$ C$_{mkt}$|   (USD, log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], marker="X", color=P.CRITICAL, linestyle="none", markersize=9,
                          markeredgecolor="white"))
    labels.append("diverged (NaN)")
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    return P.save(fig, path)


def plot_chain(chain, market, path):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0), sharey=True)
    cmap = ListedColormap(["#ffffff", P.NEUTRAL, P.CRITICAL, P.CRITICAL, P.CRITICAL])
    q = chain["quoted"]
    titles = {
        "newton": f"Unguarded Newton-Raphson: {chain['newton']['failures']} of {q} quoted "
                  f"options fail",
        "hybrid": f"Safeguarded hybrid: {chain['hybrid']['failures']} of {q} fail "
                  rf"(max |$\sigma-\sigma_{{true}}$| = {chain['hybrid']['max_sigma_err']:.0e})",
    }
    for ax, name in zip(axes, ("newton", "hybrid")):
        grid = chain["grids"][name]
        ax.pcolormesh(grid, cmap=cmap, vmin=-0.5, vmax=4.5, edgecolors="white", linewidth=1.6)
        for (i, j), code in np.ndenumerate(grid):
            if code in (DIVERGED, MAX_ITER, BAD_ROOT):
                ax.text(j + 0.5, i + 0.5, "×", ha="center", va="center", color="white",
                        fontsize=9, fontweight="bold")
            elif code == UNQUOTED:
                ax.plot(j + 0.5, i + 0.5, marker=".", markersize=2.5, color=P.AXIS)
        ax.set_title(titles[name], fontsize=10)
        cols = np.arange(0, len(CHAIN_MONEYNESS), 4)
        ax.set_xticks(cols + 0.5, [f"{CHAIN_MONEYNESS[c]:.1f}" for c in cols])
        ax.set_yticks(np.arange(len(CHAIN_DAYS)) + 0.5, [str(d) for d in CHAIN_DAYS])
        ax.set_xlabel("moneyness K / S   (S = $580)".replace("$", r"\$"))
        ax.tick_params(length=0)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.grid(False)
    axes[0].set_ylabel("days to expiry")
    legend = [Patch(facecolor=P.NEUTRAL, label="converged"),
              Patch(facecolor=P.CRITICAL, label="×  diverged to NaN / ±inf"),
              Patch(facecolor="white", edgecolor=P.AXIS, label="not quoted (time value < $0.005)"
                    .replace("$", r"\$"))]
    fig.legend(handles=legend, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.035))
    fig.suptitle(f"Synthetic SPY option chain, {market} market, every solver seeded with "
                 rf"$\sigma_0$ = {CHAIN_SIGMA0:.0%}", y=1.085, fontsize=11, color=P.INK)
    fig.tight_layout()
    return P.save(fig, path)


# --------------------------------------------------------------------------- driver
def run() -> dict:
    P.use_report_style()
    solved = [(reg, *solve_regime(reg)) for reg in REGIMES]

    headers = ["Regime", "Solver", "Iterations", "|C_BS - C_mkt|", "|sigma - sigma_true|",
               "Status", "Notes"]
    rows, csv_rows = [], []
    for reg, C_mkt, results in solved:
        for res in results:
            sig_err = abs(float(res.sigma) - reg.sigma_true) if np.isfinite(res.sigma) else float("nan")
            note = ""
            if res.steps:
                note = f"{res.steps.count('bisect')} bisection + {res.steps.count('newton')} Newton steps"
            if res.status == "diverged":
                note = f"sigma -> {float(res.sigma)}"
            rows.append([reg.label, res.method, res.iterations, sci(res.residual), sci(sig_err),
                         res.status, note])
            csv_rows.append([reg.label, res.method, res.iterations, float(res.residual), sig_err,
                             res.status])

    trap_msg = trapped_newton(REGIMES[1])
    b = REGIMES[1]
    b_C = float(bs_call(b.S, b.K, b.r, b.T, b.sigma_true))
    b_f0 = float(bs_call(b.S, b.K, b.r, b.T, b.sigma0)) - b_C
    b_sigma1 = b.sigma0 - b_f0 / float(bs_vega(b.S, b.K, b.r, b.T, b.sigma0))
    b_d1 = float(d1_d2(b.S, b.K, b.r, b.T, b_sigma1)[0])
    t_normal = np.sqrt(2.0 * 1022 * np.log(2.0))   # exp(-x) < 2^-1022   (smallest normal)
    t_zero = np.sqrt(2.0 * 1075 * np.log(2.0))     # exp(-x) < 2^-1075   (rounds to 0.0)

    chains = {market: chain_sweep(smile) for market, smile in MARKETS.items()}
    chain_rows = []
    for market, ch in chains.items():
        for name, label in (("newton", "Newton-Raphson (unguarded)"), ("hybrid", "Hybrid")):
            s = ch[name]
            chain_rows.append([market, label, ch["quoted"], s["converged"], s["diverged"],
                               s["max_iter"] + s["bad_root"], f"{s['median_iters']:.0f}",
                               s["max_iters"], sci(s["max_sigma_err"])])

    fig1 = plot_convergence(solved, FIGURES / "fig1_iv_convergence.png")
    stressed = "stressed (ATM IV 40%)"
    fig2 = plot_chain(chains[stressed], "stressed", FIGURES / "fig2_option_chain_newton_vs_hybrid.png")

    regime_lines = [f"- **Regime {reg.label}**: S = {reg.S:g}, K = {reg.K:g}, T = {reg.days}/365, "
                    f"r = {reg.r:.1%}, sigma_true = {reg.sigma_true:.0%}, sigma0 = {reg.sigma0:.0%}, "
                    f"C_mkt = {C_mkt:.10f}, Vega(sigma0) = "
                    f"{float(bs_vega(reg.S, reg.K, reg.r, reg.T, reg.sigma0)):.4g}"
                    for reg, C_mkt, _ in solved]
    report = "\n\n".join([
        "# Stress Test 1 - Implied volatility root finding",
        "Stopping rule for every solver: |C_BS(sigma) - C_mkt| < 1e-12 (float64). "
        "*Iterations* = number of update steps sigma_n -> sigma_n+1 (Brent: SciPy's count).",
        "\n".join(regime_lines),
        "## Table 1 - Solver comparison",
        md_table(headers, rows, ["l", "l", "r", "r", "r", "l", "l"]),
        "## IEEE 754 exceptions: flagged, not trapped",
        f"Newton on Regime B with `np.errstate(all='raise')` stops immediately with:\n\n"
        f"    {trap_msg}\n\n"
        f"It is raised at n = 1: f(sigma0) = {b_f0:.6g} and Vega(sigma0) = "
        f"{float(bs_vega(b.S, b.K, b.r, b.T, b.sigma0)):.4g} give sigma1 = {b_sigma1:.4g}; there "
        f"d1 = {b_d1:.4g}, so exp(-d1^2/2) = exp({-0.5 * b_d1 * b_d1:.3g}) underflows and Vega = 0. "
        "With the default (`'ignore'`, i.e. IEEE 754 default handling) the same code runs on: "
        "the next step divides by 0 (sigma2 = -inf), and the residual at sigma2 is NaN "
        "- no error is ever raised.",
        "## Where exp(-d1^2/2) underflows",
        f"Smallest normal float64 = 2^-1022 = {np.finfo(np.float64).tiny:.4g}; smallest subnormal = "
        f"2^-1074 = {np.finfo(np.float64).smallest_subnormal:.4g}. exp(-d1^2/2) is subnormal for "
        f"|d1| > {t_normal:.4f} and rounds to exactly 0.0 for |d1| > {t_zero:.4f}.",
        md_table(["d1", "exp(-d1^2/2)", "IEEE 754 class"], underflow_rows(), ["r", "r", "l"]),
        "## Table 2 - Synthetic option chain (25 strikes x 14 expiries, sigma0 = 15%)",
        f"Options whose time value is below ${MIN_TIME_VALUE} are treated as not quoted.",
        md_table(["Market", "Solver", "Quoted", "Converged", "Diverged (NaN/inf)",
                  "Other failures", "Median iters", "Max iters", "Max |sigma err|"], chain_rows,
                 ["l", "l", "r", "r", "r", "r", "r", "r", "r"]),
        f"Figures: `{fig1.relative_to(FIGURES.parent)}`, `{fig2.relative_to(FIGURES.parent)}`",
    ])
    write_text(RESULTS / "stress_test_1_implied_vol.md", report)
    write_csv(RESULTS / "stress_test_1_implied_vol.csv",
              ["regime", "solver", "iterations", "residual", "sigma_error", "status"], csv_rows)
    print(report, "\n")

    by = {(reg.label[0], res.method): res for reg, _, results in solved for res in results}
    st = chains[stressed]
    return {
        "newton_atm_iters": by[("A", "Newton-Raphson")].iterations,
        "bisection_atm_iters": by[("A", "Bisection")].iterations,
        "bisection_otm_iters": by[("B", "Bisection")].iterations,
        "newton_otm_status": by[("B", "Newton-Raphson")].status,
        "newton_otm_iters": by[("B", "Newton-Raphson")].iterations,
        "hybrid_otm_iters": by[("B", "Hybrid")].iterations,
        "hybrid_otm_residual": float(by[("B", "Hybrid")].residual),
        "brent_otm_iters": by[("B", "Brent (SciPy)")].iterations,
        "chain_quoted": st["quoted"],
        "chain_newton_failures": st["newton"]["failures"],
        "chain_hybrid_failures": st["hybrid"]["failures"],
        "chain_hybrid_max_sigma_err": st["hybrid"]["max_sigma_err"],
        "trap_message": trap_msg,
    }
