"""Какие точки закрыты в трёх сценариях и как растёт время с размером."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_closures(names, series, path):
    """series: список (подпись, вектор 0/1)."""
    path = Path(path)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    index = np.arange(len(names))
    width = 0.25
    for k, (title, values) in enumerate(series):
        ax.bar(index + (k - 1) * width, values, width=width, label=title)
    ax.set_xticks(index, names, rotation=45, ha="right")
    ax.set_ylabel("1 — закрыта")
    ax.set_ylim(0, 1.35)
    ax.legend(loc="upper center", ncol=3, frameon=False)
    ax.set_title("Кого закрываем")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_scale(rows, path):
    path = Path(path)
    ns = [r["n"] for r in rows]
    times = [r["milp_seconds"] for r in rows]
    gaps = [0.0 if r["integrality_gap"] is None else r["integrality_gap"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].plot(ns, times, marker="o", color="#3d5a80")
    axes[0].set_xlabel("число точек")
    axes[0].set_ylabel("секунды")
    axes[0].set_title("Время MILP")
    axes[1].plot(ns, gaps, marker="o", color="#9b2226")
    axes[1].set_xlabel("число точек")
    axes[1].set_ylabel("зазор (MILP − LP) / MILP")
    axes[1].set_title("Интегральный зазор")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
