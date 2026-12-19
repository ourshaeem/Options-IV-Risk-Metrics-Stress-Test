"""One Matplotlib style for every figure in the report.

Colour encodes the *role* of a method, identically in every figure, using the
first three slots of a palette validated for colour-vision deficiency
(all-pairs CVD separation >= 12.6 OKLab dE):

    FIX       blue    the robust method   (hybrid solver, Welford, shrinkage)
    NAIVE     orange  the textbook method (unguarded Newton, one-pass, raw Sigma)
    BASELINE  aqua    slow-but-safe reference (bisection, two-pass + Kahan, pairwise)

Failures are marked with CRITICAL red *plus* an "x" glyph and a text label, never
by colour alone.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; no GUI needed
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

FIX, NAIVE, BASELINE = "#257de0", "#f47230", "#00b894"
CRITICAL = "#dc3c3d"
NEUTRAL = "#d4d4d4"                 # "nothing wrong here" cells
INK, INK2 = "#191919", "#666666"    # primary / secondary text
GRID, AXIS = "#e7e7e7", "#c2c2c2"   # hairline grid, baseline / axis


def use_report_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.sf": "Arial",
        "mathtext.cal": "Arial",   # avoid a lookup of the 'cursive' family
        "mathtext.fallback": "stixsans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelsize": 10,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def style_axes(ax, *, grid_axis: str = "both") -> None:
    """Recessive chrome: hairline grid, no top/right spines."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis=grid_axis, which="major")
    ax.grid(False, which="minor")
    ax.tick_params(length=3, width=0.6)


def series(ax, x, y, color, label, *, marker="o", markersize=6, markevery=None, zorder=3, **kw):
    """A 2 px line with >= 8 px markers that carry a white ring (legible where lines cross)."""
    return ax.plot(x, y, color=color, label=label, marker=marker, markersize=markersize,
                   markeredgecolor="white", markeredgewidth=1.3, markevery=markevery,
                   zorder=zorder, **kw)


def reference_line(ax, y, text, *, ha="right", va="bottom", x_text=None, dy=2):
    """Horizontal limit/threshold line: 1.5 px dashed, secondary ink, named at its end."""
    ax.axhline(y, color=INK2, linewidth=1.1, linestyle=(0, (6, 4)), zorder=2)
    x_text = ax.get_xlim()[1] if x_text is None else x_text
    ax.annotate(text, xy=(x_text, y), xytext=(-2 if ha == "right" else 2, dy if va == "bottom" else -dy),
                textcoords="offset points", ha=ha, va=va, fontsize=8.5, color=INK2, zorder=4)


def rounded_bar(ax, x_left, width, value, color, *, radius_pt=3.0, zorder=3):
    """Bar from the 0 baseline to `value` with a rounded data end and a square base.

    Call after the axis limits are final: the corner radius is converted from
    points to data units in both directions so it stays circular on screen.
    """
    fig = ax.figure
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())  # inches
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    x_per_in, y_per_in = (x1 - x0) / bbox.width, (y1 - y0) / bbox.height
    rx = min(radius_pt / 72.0 * x_per_in, 0.45 * width)
    ry = min(radius_pt / 72.0 * y_per_in, 0.45 * abs(value)) if value else 0.0
    if value == 0:
        return
    bottom, height = (0.0, value) if value > 0 else (value, -value)
    ax.add_patch(FancyBboxPatch((x_left, bottom), width, height,
                                boxstyle=f"round,pad=0,rounding_size={rx}",
                                mutation_aspect=ry / rx if rx else 1.0,
                                facecolor=color, edgecolor="none", zorder=zorder))
    # square off the baseline end by overpainting the half of the bar next to 0
    half = height / 2.0
    ax.add_patch(Rectangle((x_left, 0.0 if value > 0 else -half), width, half,
                           facecolor=color, edgecolor="none", zorder=zorder))


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path
