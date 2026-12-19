"""Common style of the manuscript figures.

Each figure is drawn at the width at which main.tex prints it, so that a size in
points in a script is the size in the PDF: text 8 pt (axis labels and panel titles
9 pt), data curves 1.2 pt, axes, grid and auxiliary lines 0.6 pt.
"""
import matplotlib as mpl

TEXTWIDTH = 451.28 / 72      # \textwidth of main.tex in inches, measured in main.pdf
FONT, LABEL = 8, 9          # pt
LW, LW_AUX = 1.2, 0.6       # pt
MS = 5                      # pt


def width(frac):
    """Figure width in inches for \\includegraphics[width=frac\\textwidth]."""
    return frac * TEXTWIDTH


def lighten(color, f=0.55):
    """Mix a colour with white; f=0 keeps the colour, f=1 gives white."""
    r, g, b = mpl.colors.to_rgb(color)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


mpl.rcParams.update({
    'font.size': FONT,
    'axes.labelsize': LABEL,
    'axes.titlesize': LABEL,
    'xtick.labelsize': FONT,
    'ytick.labelsize': FONT,
    'legend.fontsize': FONT,
    'legend.title_fontsize': LABEL,
    'lines.linewidth': LW,
    'lines.markersize': MS,
    'axes.linewidth': LW_AUX,
    'grid.linewidth': LW_AUX,
    'patch.linewidth': LW_AUX,
    'xtick.major.width': LW_AUX,
    'ytick.major.width': LW_AUX,
    'xtick.minor.width': LW_AUX,
    'ytick.minor.width': LW_AUX,
})
