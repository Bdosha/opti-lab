"""Два простых графика: сколько чего делаем и сколько стоит ещё одна единица ресурса."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_plan(products, x, path):
    path = Path(path)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = ["#3d6b4f" if v > 1e-6 else "#c4c4c4" for v in x]
    ax.bar(products, x, color=colors)
    ax.set_ylabel("штук в месяц")
    ax.set_title("План выпуска")
    for i, v in enumerate(x):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_shadows(resources, duals, path):
    path = Path(path)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(resources[::-1], np.asarray(duals)[::-1], color="#3d5a80")
    ax.set_xlabel("руб прибыли на единицу ресурса")
    ax.set_title("Теневые цены запасов")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
