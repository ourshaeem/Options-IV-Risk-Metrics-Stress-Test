"""Stress Test 3 - ill-conditioned covariance matrices in portfolio optimisation (slides 8-9).

  * sweep corr(SPY, IVV) = rho from 0.5 to 0.9999
  * kappa_2 of the raw and the shrunk covariance matrix
  * median weight swing ||dw||_2 when every entry of Sigma gets 0.01 % noise
  * model-risk check: weights optimised at rho = 0.9999 held when the truth is rho = 0.999
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .. import plotting as P
from ..portfolio import (QQQ_MARKET_CORR, TICKERS, VOLS, condition_number, etf_covariance,
                         min_variance_weights, perturbation_test, shrink_covariance)
from .common import FIGURES, RESULTS, md_table, sci, write_csv, write_text

ALPHA, EPS, TRIALS = 0.05, 1e-4, 500
ONE_MINUS_RHO = np.array([0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001,
                          5e-4, 2e-4, 1e-4])
TABLE_RHOS = (0.50, 0.80, 0.95, 0.99, 0.999, 0.9999)


def sweep():
    rows = []
    for omr in ONE_MINUS_RHO:
        rho = 1.0 - omr
        cov = etf_covariance(rho)
        reg = shrink_covariance(cov, ALPHA)
        w_raw, w_reg = min_variance_weights(cov), min_variance_weights(reg)
        swing_raw, not_pd_raw = perturbation_test(cov, EPS, TRIALS)
        swing_reg, not_pd_reg = perturbation_test(cov, EPS, TRIALS, alpha=ALPHA)
        rows.append({
            "rho": rho, "one_minus_rho": omr,
            "kappa_raw": condition_number(cov), "kappa_reg": condition_number(reg),
            "w_raw": w_raw, "w_reg": w_reg,
            "swing_raw": swing_raw, "swing_reg": swing_reg,
            "not_pd_raw": not_pd_raw, "not_pd_reg": not_pd_reg,
            "gross_raw": float(np.abs(w_raw).sum()), "gross_reg": float(np.abs(w_reg).sum()),
            # observed amplification of relative error: (||dw|| / ||w||) / eps   (compare with kappa)
            "amplification": swing_raw / np.linalg.norm(w_raw) / EPS,
        })
    return rows


def shrinkage_cap(rho: float = 1.0) -> float:
    """Upper bound on kappa_2(Sigma_reg) as lambda_min -> 0:  ((1-a) l_max + a mu) / (a mu)."""
    cov = etf_covariance(rho)
    lam_max, mu = np.linalg.eigvalsh(cov)[-1], np.trace(cov) / cov.shape[0]
    return float(((1 - ALPHA) * lam_max + ALPHA * mu) / (ALPHA * mu))


def model_risk(rho_estimated=0.9999, rho_true=0.999):
    """Annualised volatility of weights optimised at rho_estimated when the truth is rho_true."""
    est, truth = etf_covariance(rho_estimated), etf_covariance(rho_true)
    out = {}
    for name, cov in (("raw", est), ("shrunk", shrink_covariance(est, ALPHA))):
        w = min_variance_weights(cov)
        out[name] = (float(np.sqrt(w @ est @ w)), float(np.sqrt(w @ truth @ w)))
    best = min_variance_weights(truth)
    out["optimal"] = float(np.sqrt(best @ truth @ best))
    return out


# --------------------------------------------------------------------------- figure
def _rho_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(0.7, 6e-5)                       # inverted: correlation increases to the right
    ticks = [0.5, 0.1, 0.01, 0.001, 0.0001]
    ax.set_xticks(ticks, ["0.5", "0.9", "0.99", "0.999", "0.9999"])
    ax.minorticks_off()
    ax.set_xlabel(r"correlation $\rho$(SPY, IVV)   (log scale in 1 $-$ $\rho$)")


def plot_conditioning(rows, path):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.5))
    omr = np.array([r["one_minus_rho"] for r in rows])
    last = rows[-1]

    P.style_axes(ax)
    ax.set_yscale("log")
    _rho_axis(ax)
    P.series(ax, omr, [r["kappa_raw"] for r in rows], P.NAIVE, r"raw sample $\Sigma$")
    P.series(ax, omr, [r["kappa_reg"] for r in rows], P.FIX,
             rf"shrunk $\Sigma_{{reg}}$ ($\alpha$ = {ALPHA})", marker="s")
    ax.set_ylim(2, 2e5)
    cap = shrinkage_cap()
    P.reference_line(ax, cap, f"shrinkage cap = {cap:.1f}", x_text=6e-5, ha="right", va="top",
                     dy=12)
    for key, dy, fmt in (("kappa_raw", 6, "{:,.0f}"), ("kappa_reg", 6, "{:.1f}")):
        ax.annotate(fmt.format(last[key]), xy=(last["one_minus_rho"], last[key]), xytext=(-8, dy),
                    textcoords="offset points", ha="right", va="bottom", fontsize=9, color=P.INK)
    ax.set_ylabel(r"condition number $\kappa_2(\Sigma) = \lambda_{max} / \lambda_{min}$")
    ax.set_title(r"Condition number vs. SPY/IVV correlation")
    ax.legend(loc="upper left")

    P.style_axes(bx)
    bx.set_yscale("log")
    _rho_axis(bx)
    P.series(bx, omr, [r["swing_raw"] for r in rows], P.NAIVE, r"raw sample $\Sigma$")
    P.series(bx, omr, [r["swing_reg"] for r in rows], P.FIX,
             rf"shrunk $\Sigma_{{reg}}$ ($\alpha$ = {ALPHA})", marker="s")
    bx.set_ylim(2e-5, 2e2)
    P.reference_line(bx, EPS, r"input noise $\varepsilon$ = 1e-4", x_text=6e-5, ha="right",
                     va="top", dy=4)
    for key, dy, fmt in (("swing_raw", 6, "{:.1f}"), ("swing_reg", 6, "{:.5f}")):
        bx.annotate(fmt.format(last[key]), xy=(last["one_minus_rho"], last[key]), xytext=(-8, dy),
                    textcoords="offset points", ha="right", va="bottom", fontsize=9, color=P.INK)
    bx.set_ylabel(r"weight swing $\|\Delta w\|_2$   (median of 500 trials)")
    bx.set_title(r"Weight swing from 0.01% noise in $\Sigma$")
    bx.legend(loc="upper left")
    fig.tight_layout(w_pad=3)
    return P.save(fig, path)


# --------------------------------------------------------------------------- driver
def run() -> dict:
    P.use_report_style()
    rows = sweep()

    def pct(w):
        return "[" + ", ".join(f"{100 * v:+.0f}%" for v in w) + "]"

    table = []
    for r in rows:
        if not any(np.isclose(r["rho"], t) for t in TABLE_RHOS):
            continue
        table.append([f"{r['rho']:.4f}", f"{r['kappa_raw']:,.1f}", f"{r['kappa_reg']:.1f}",
                      f"{r['swing_raw']:.4g}", f"{r['swing_reg']:.2g}", pct(r["w_raw"]),
                      pct(r["w_reg"]), f"{r['gross_raw']:.1f}x", f"{100 * r['not_pd_raw']:.0f}%",
                      f"{r['amplification']:,.0f}"])
    mr = model_risk()
    fig5 = plot_conditioning(rows, FIGURES / "fig5_covariance_conditioning.png")
    last = rows[-1]

    report = "\n\n".join([
        "# Stress Test 3 - Covariance conditioning and minimum-variance weights",
        f"Assets {', '.join(TICKERS)}; vols {', '.join(f'{v:.1%}' for v in VOLS)}; "
        f"corr(QQQ, market factor) = {QQQ_MARKET_CORR}; shrinkage alpha = {ALPHA}; noise eps = "
        f"{EPS:g} (relative, symmetric, every entry); {TRIALS} trials per rho (median reported).",
        "## Table 6 - Conditioning, weight stability and leverage",
        md_table(["rho(SPY,IVV)", "kappa2(raw)", "kappa2(shrunk)", "median ||dw|| raw",
                  "median ||dw|| shrunk", "raw weights [SPY, QQQ, IVV]",
                  "shrunk weights [SPY, QQQ, IVV]", "raw gross leverage",
                  "noisy Sigma not PD", "observed amplification"], table),
        f"At rho = 0.9999 shrinkage lowers kappa2 by {last['kappa_raw'] / last['kappa_reg']:,.0f}x "
        f"and the median weight swing by {last['swing_raw'] / last['swing_reg']:,.0f}x. "
        f"Theoretical cap on kappa2(shrunk) as lambda_min -> 0: {shrinkage_cap():.1f}. "
        "'Observed amplification' = (||dw|| / ||w||) / eps; perturbation theory bounds it by "
        "roughly kappa2.",
        "## Model-risk check",
        f"Weights optimised at rho = 0.9999 but held when the true correlation is 0.999 "
        f"(annualised volatility): raw {mr['raw'][0]:.2%} expected -> {mr['raw'][1]:.2%} realised; "
        f"shrunk {mr['shrunk'][0]:.2%} expected -> {mr['shrunk'][1]:.2%} realised; "
        f"true optimum {mr['optimal']:.2%}.",
        f"Figure: `{fig5.relative_to(FIGURES.parent)}`",
    ])
    write_text(RESULTS / "stress_test_3_covariance.md", report)
    write_csv(RESULTS / "stress_test_3_covariance.csv",
              ["rho", "kappa_raw", "kappa_shrunk", "median_swing_raw", "median_swing_shrunk",
               "w_spy_raw", "w_qqq_raw", "w_ivv_raw", "w_spy_shrunk", "w_qqq_shrunk", "w_ivv_shrunk",
               "gross_leverage_raw", "frac_noisy_not_pd_raw", "observed_amplification"],
              [[r["rho"], r["kappa_raw"], r["kappa_reg"], r["swing_raw"], r["swing_reg"],
                *r["w_raw"], *r["w_reg"], r["gross_raw"], r["not_pd_raw"], r["amplification"]]
               for r in rows])
    print(report, "\n")
    return {
        "kappa_raw_9999": last["kappa_raw"], "kappa_reg_9999": last["kappa_reg"],
        "swing_raw_9999": last["swing_raw"], "swing_reg_9999": last["swing_reg"],
        "kappa_ratio": last["kappa_raw"] / last["kappa_reg"],
        "swing_ratio": last["swing_raw"] / last["swing_reg"],
        "w_raw_9999": [float(v) for v in last["w_raw"]],
        "gross_raw_9999": last["gross_raw"],
        "not_pd_9999": last["not_pd_raw"],
        "model_risk": mr,
    }
