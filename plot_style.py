"""Shared matplotlib style so every figure matches the slide deck."""
import matplotlib.pyplot as plt

INDEX_C = "#2563EB"    # blue  - hash index / "our method"
BRUTE_C = "#EA580C"    # orange - brute force baseline
ACCENT_C = "#16A34A"   # green - correct match highlight
MUTED_C = "#6B7280"    # gray  - annotations
INK = "#111827"


def apply_style():
    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelcolor": INK,
        "axes.edgecolor": "#D1D5DB",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E5E7EB",
        "grid.linewidth": 0.8,
        "xtick.color": "#374151",
        "ytick.color": "#374151",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
    })
