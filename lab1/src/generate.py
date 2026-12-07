"""Данные варианта 18. Числа пляшут от seed, каркас задачи зафиксирован."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
DATA = LAB / "data"

SEED = 10003
N_STUDENT = 3
Q_GROUP = 0
Y_YEAR = 26
VARIANT = 1 + (17 * N_STUDENT + 7 * Q_GROUP + Y_YEAR) % 20

PRODUCTS = ["стол", "стул", "шкаф", "тумба", "полка", "кровать"]
RESOURCES = [
    ("древесина", "м3"),
    ("станочное время", "ч"),
    ("краска", "л"),
    ("сборка", "чел-ч"),
]

# Каркас подобран так, чтобы в оптимуме одновременно упирались дерево, время и краска,
# а тумба и полка не влезали. Seed только чуть шевелит цифры, чтобы не развалить этот каркас.
BASE_PROFIT = np.array([3200, 900, 7000, 2200, 500, 5400], dtype=float)
BASE_DEMAND = np.array([40, 80, 15, 30, 50, 20], dtype=float)
BASE_USE = np.array(
    [
        [1.20, 0.15, 1.80, 0.60, 0.40, 0.40],
        [2.0, 0.6, 3.0, 1.5, 1.0, 5.5],
        [0.40, 0.35, 0.50, 0.80, 0.90, 0.30],
        [1.5, 0.5, 2.5, 1.2, 0.8, 2.0],
    ],
    dtype=float,
)
BASE_STOCK = np.array([40.0, 100.0, 20.0, 85.0], dtype=float)


def build_arrays(seed=SEED):
    rng = np.random.default_rng(seed)
    profit = np.rint(BASE_PROFIT * rng.uniform(0.98, 1.02, size=6) / 10) * 10
    demand = np.maximum(1, np.rint(BASE_DEMAND * rng.uniform(0.98, 1.02, size=6)))
    use = np.round(BASE_USE * rng.uniform(0.98, 1.02, size=BASE_USE.shape), 2)
    stock = np.round(BASE_STOCK * rng.uniform(0.98, 1.02, size=4), 1)
    return profit, demand, use, stock


def save(seed=SEED):
    DATA.mkdir(parents=True, exist_ok=True)
    profit, demand, use, stock = build_arrays(seed)

    products = pd.DataFrame(
        {
            "product": PRODUCTS,
            "profit_rub": profit,
            "demand_units": demand,
        }
    )
    resources = pd.DataFrame(
        {
            "resource": [name for name, _ in RESOURCES],
            "unit": [unit for _, unit in RESOURCES],
            "stock": stock,
        }
    )
    use_df = pd.DataFrame(use, columns=PRODUCTS)
    use_df.insert(0, "resource", [name for name, _ in RESOURCES])

    products.to_csv(DATA / "products.csv", index=False)
    resources.to_csv(DATA / "resources.csv", index=False)
    use_df.to_csv(DATA / "consumption.csv", index=False)

    meta = {
        "N": N_STUDENT,
        "Q": Q_GROUP,
        "Y": Y_YEAR,
        "V": VARIANT,
        "seed": seed,
        "note": (
            "Прибыль, спрос, нормы расхода и запасы получены из базовой таблицы "
            "умножением на множители uniform от numpy Generator(seed). "
            "База лежит в src/generate.py: BASE_PROFIT, BASE_DEMAND, BASE_USE, BASE_STOCK."
        ),
    }
    (DATA / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return products, resources, use_df


def load():
    products = pd.read_csv(DATA / "products.csv")
    resources = pd.read_csv(DATA / "resources.csv")
    use = pd.read_csv(DATA / "consumption.csv")
    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    return {
        "products": products["product"].tolist(),
        "profit": products["profit_rub"].to_numpy(dtype=float),
        "demand": products["demand_units"].to_numpy(dtype=float),
        "resources": resources["resource"].tolist(),
        "units": resources["unit"].tolist(),
        "stock": resources["stock"].to_numpy(dtype=float),
        "use": use[products["product"].tolist()].to_numpy(dtype=float),
        "meta": meta,
    }


if __name__ == "__main__":
    save()
