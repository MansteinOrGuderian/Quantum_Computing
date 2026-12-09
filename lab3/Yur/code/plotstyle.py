"""Matplotlib style shared by all figures (vector PDF for the LaTeX report)."""

from __future__ import annotations

import logging
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

# categorical slots in fixed order (validated palette), plus ink and chrome to paint plots
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
MARKERS = ["o", "s", "^", "D"]  # secondary encoding for print / CVD
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b4b4b4"

WIDTH = 6.1  # inches, close to \textwidth

def setup() -> None:
    matplotlib.use("Agg")  # file output only, no GUI backend needed
    # Harmless font messages: the regular CMU Sans Serif face is declared as
    # weight 500, and fontTools comments on its tables when embedding it in PDF.
    logging.getLogger("matplotlib.font_manager").addFilter(
        lambda r: "Failed to find font weight" not in r.getMessage()
    )
    logging.getLogger("fontTools").setLevel(logging.ERROR)

    names = {f.name for f in font_manager.fontManager.ttflist}
    family = "CMU Sans Serif" if "CMU Sans Serif" in names else "DejaVu Sans"
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "legend.fontsize": 8.5,
            "mathtext.fontset": "cm",
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK2,
            "axes.titlecolor": INK,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "text.color": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "lines.linewidth": 1.6,
            "lines.markersize": 5,
            "pdf.fonttype": 42,
            # ASCII "-" for negative numbers: some builds of CMU Sans Serif lack U+2212
            "axes.unicode_minus": False,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def comma(decimals: int | None = None) -> FuncFormatter:
    """Numbers formatter with a decimal comma (Ukrainian typography) and ASCII minus."""

    def fmt(v, _pos):
        s = f"{v:.{decimals}f}" if decimals is not None else f"{v:g}"
        return s.replace(".", ",")

    return FuncFormatter(fmt)


def num(v: float, decimals: int = 3) -> str:
    return f"{v:.{decimals}f}".replace(".", ",")
