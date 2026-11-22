"""
Chart styling for the project.

One place defines the palette and the mark rules so every figure in the
report reads as one system. The palette below is a validated categorical set
(lightness band, chroma floor, CVD separation and normal-vision separation
all pass on the adjacent pairlist).

Two of the four categorical slots fall below 3:1 contrast on the light
surface, so the "relief" rule applies: every chart built here either carries
direct value labels or is printed next to its source table in the notebook.
That is why `barh` and `bars` label their marks by default.

Conventions followed throughout:
  * one value axis - never a second y-scale;
  * categorical hues assigned in fixed slot order, never cycled;
  * a legend whenever there are 2+ series, and direct labels for <= 4;
  * recessive grid and axes; no chart junk;
  * value text in ink tokens, never in a series colour.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from . import config as C

# --------------------------------------------------------------------------
# Tokens
# --------------------------------------------------------------------------

SURFACE = "#fcfcfb"
PAGE = "#f9f9f7"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"

# Fixed categorical order - do not reorder, do not cycle.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#6250d6", "#e34948"]

# Single-hue sequential ramp (blue), light -> dark
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
       "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
       "#184f95", "#104281", "#0d366b"]

# Stable colour per category, so a filter never repaints survivors
BODY_COLORS = {"Car": SERIES[0], "SUV": SERIES[1], "Pickup": SERIES[2], "Van": SERIES[3]}
FUEL_COLORS = {"Gas": SERIES[0], "Diesel": SERIES[1],
               "Hybrid/Electric": SERIES[2], "Other": SERIES[3]}


def setup_style() -> None:
    """Apply the project's matplotlib defaults. Call once per notebook."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",

        "font.size": 10.5,
        "font.family": "sans-serif",
        "text.color": INK_PRIMARY,

        "axes.titlesize": 12.5,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK_PRIMARY,
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelsize": 10,
        "axes.labelcolor": INK_SECONDARY,
        "axes.edgecolor": INK_MUTED,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,

        "grid.color": "#e6e5e1",
        "grid.linewidth": 0.8,

        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.direction": "out",
        "ytick.direction": "out",

        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "legend.labelcolor": INK_SECONDARY,

        "lines.linewidth": 2.0,
        "lines.markersize": 5.0,
    })


def esc(s):
    """
    Escape '$' for matplotlib text.

    Matplotlib treats text between two '$' as mathtext, so an income label
    like "$10,000 to $14,999" silently renders as "10,000to14,999". Every
    axis label built from a currency string must go through this.
    """
    if isinstance(s, str):
        return s.replace("$", r"\$")
    return [str(x).replace("$", r"\$") for x in s]


def _fmt(v: float) -> str:
    if v >= 1_000_000:
        return f"{v/1_000_000:.1f}M"
    if v >= 1_000:
        return f"{v/1_000:.1f}k"
    if isinstance(v, float) and not float(v).is_integer():
        return f"{v:.2f}"
    return f"{v:,.0f}"


def barh(ax, labels, values, color=None, title="", xlabel="",
         label_values=True, pct=False):
    """
    Horizontal bars, longest at the top. Use for ranked categories with long
    names (nameplates, makes) - never a rotated vertical bar.
    """
    y = np.arange(len(labels))
    col = color or SERIES[0]
    ax.barh(y, values, height=0.74, color=col, edgecolor=SURFACE, linewidth=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    if label_values:
        span = max(values) if len(values) else 1
        for yi, v in zip(y, values):
            txt = f"{v:.1%}" if pct else _fmt(v)
            ax.text(v + span * 0.012, yi, txt, va="center", ha="left",
                    fontsize=9, color=INK_SECONDARY)
        ax.set_xlim(0, span * 1.14)
    return ax


def bars(ax, labels, values, color=None, title="", ylabel="",
         label_values=True, rotate=0):
    """Vertical bars for a small number of short-named categories."""
    x = np.arange(len(labels))
    col = color or SERIES[0]
    cols = [col] * len(labels) if isinstance(col, str) else col
    ax.bar(x, values, width=0.68, color=cols, edgecolor=SURFACE, linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=rotate,
                       ha="right" if rotate else "center")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    if label_values:
        span = max(values) if len(values) else 1
        for xi, v in zip(x, values):
            ax.text(xi, v + span * 0.015, _fmt(v), ha="center", va="bottom",
                    fontsize=9, color=INK_SECONDARY)
        ax.set_ylim(0, span * 1.14)
    return ax


def stacked_bars(ax, index_labels, series: dict, colors: dict | None = None,
                 title="", ylabel="", normalize=False):
    """
    Stacked vertical bars with a 2px surface gap between segments.

    `series` is {name: values}. Keeps a legend (identity is never colour
    alone) and is always printed beside its source table in the notebook.
    """
    x = np.arange(len(index_labels))
    names = list(series.keys())
    mat = np.vstack([np.asarray(series[n], dtype=float) for n in names])
    if normalize:
        tot = mat.sum(axis=0)
        tot[tot == 0] = 1
        mat = mat / tot

    bottom = np.zeros(mat.shape[1])
    for i, n in enumerate(names):
        col = (colors or {}).get(n, SERIES[i % len(SERIES)])
        ax.bar(x, mat[i], bottom=bottom, width=0.70, label=n,
               color=col, edgecolor=SURFACE, linewidth=1.4)
        bottom += mat[i]

    ax.set_xticks(x)
    ax.set_xticklabels(index_labels, rotation=30, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    if normalize:
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
              ncol=min(len(names), 4))
    return ax


def line(ax, x, y, color=None, title="", xlabel="", ylabel="", label=None):
    ax.plot(x, y, color=color or SERIES[0], linewidth=2.0, label=label,
            solid_capstyle="round")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return ax


def save(fig, name: str) -> str:
    """Save to images/ and return the path, for embedding in the report."""
    path = C.IMAGES / name
    fig.savefig(path)
    return str(path.relative_to(C.PROJECT_ROOT))


def gini(values) -> float:
    """
    Gini coefficient of an item-popularity vector.

    0 = every vehicle equally owned, 1 = all ownership on one vehicle. Used
    to quantify popularity concentration rather than assert it.
    """
    v = np.sort(np.asarray(values, dtype=float))
    n = len(v)
    if n == 0 or v.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2 * idx - n - 1).dot(v) / (n * v.sum()))


def lorenz(values):
    """Lorenz curve points (cumulative item share, cumulative ownership share)."""
    v = np.sort(np.asarray(values, dtype=float))
    cum = np.cumsum(v) / v.sum()
    return np.linspace(0, 1, len(v) + 1), np.concatenate([[0], cum])
