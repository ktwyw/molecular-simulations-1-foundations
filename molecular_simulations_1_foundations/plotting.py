"""Shared publication Matplotlib style and panel helpers for molecular_simulations_1_foundations."""

from __future__ import annotations


def use_style() -> None:
    """Apply the standard publication Matplotlib style used across the book."""
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return

    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 11,
            "legend.fontsize": 9.5,
            "legend.frameon": False,
            "axes.linewidth": 1.0,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "lines.linewidth": 1.6,
            "lines.markersize": 5.5,
            "errorbar.capsize": 2.5,
            "mathtext.fontset": "cm",
            "figure.constrained_layout.use": True,
        }
    )


def panel_label(ax, text: str, x: float | None = None, y: float | None = None, **kwargs) -> None:
    """Attach a panel label such as '(a)' to the Axes title (or upper-left corner if untitled or x, y given)."""
    title = ax.get_title() if hasattr(ax, "get_title") else ""
    if x is None and y is None and not kwargs and title:
        if not title.lstrip().startswith(text):
            ax.set_title(f"{text} {title}")
        return
    opts = {
        "transform": getattr(ax, "transAxes", None),
        "fontsize": 11,
        "fontweight": "bold",
        "va": "top",
        "ha": "left",
        "bbox": {"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.2},
    }
    opts.update(kwargs)
    ax.text(0.03 if x is None else x, 0.95 if y is None else y, text, **opts)
