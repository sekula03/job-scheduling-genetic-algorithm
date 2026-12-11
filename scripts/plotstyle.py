"""
Figures are rendered at the exact size they're placed in the thesis (6.698in
x 3.906in) so the rcParams point sizes below are the true printed sizes,
matching the TNR 12 body text: title/axis labels at 12, ticks at 11, legend
at 10.
"""

import matplotlib.pyplot as plt
from matplotlib.ticker import Formatter

FIGSIZE = (6.698, 3.906)
DPI = 300

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
})


class MillionsFormatter(Formatter):
    """Y-axis values as N×10⁶, with just enough decimals to keep adjacent
    ticks distinguishable. A fixed sig-fig count (e.g. %g) silently collides
    when the makespan barely varies across generations (e.g. jobs0 m2/m3,
    where ticks 500,000 apart differ only in the 4th decimal of the mantissa).
    """

    def set_locs(self, locs):
        scaled = sorted({v / 1e6 for v in locs if v != 0})
        for d in range(7):
            if len({round(v, d) for v in scaled}) == len(scaled):
                self._decimals = d
                return
        self._decimals = 6

    def __call__(self, x, pos=None):
        if x == 0:
            return "0"
        decimals = getattr(self, "_decimals", 0)
        return f"{x / 1e6:.{decimals}f}×10⁶"
