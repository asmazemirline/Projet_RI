"""Courbes Précision–Rappel."""

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # pas d'affichage : on écrit directement des fichiers PNG
import matplotlib.pyplot as plt  # noqa: E402

from .evaluation import RECALL_LEVELS  # noqa: E402


def plot_pr_curves(
    curves: Dict[str, List[Tuple[float, float]]], title: str, path: Path
) -> None:
    """Courbe Précision–Rappel (un point par rang) pour chaque modèle."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for model, points in curves.items():
        ax.plot([r for r, _ in points], [p for _, p in points], label=model)
    _finish(fig, ax, title, path)


def plot_interpolated_curves(
    curves: Dict[str, Sequence[float]], title: str, path: Path
) -> None:
    """Courbes interpolées (11 niveaux de rappel) pour chaque modèle."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for model, values in curves.items():
        ax.plot(RECALL_LEVELS, values, marker="o", label=model)
    _finish(fig, ax, title, path)


def _finish(fig, ax, title: str, path: Path) -> None:
    ax.set_xlabel("Rappel")
    ax.set_ylabel("Précision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
