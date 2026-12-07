"""Сеть переброски бригад. Seed 10003 слегка двигает времена, запасы и лимиты дорог."""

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

BASES = ["Север", "Юг", "Центр", "Восток", "Запад"]
POINTS = ["Школа", "Больница", "Вокзал", "Рынок", "Мост", "Промзона"]

# Суммарный запас больше спроса с запасом на сценарий +20%.
BASE_SUPPLY = np.array([7, 6, 8, 6, 7], dtype=float)  # 34
BASE_DEMAND = np.array([4, 5, 4, 6, 4, 4], dtype=float)  # 27


def build_arrays(seed=SEED):
    rng = np.random.default_rng(seed)
    supply = BASE_SUPPLY + rng.integers(-1, 2, size=len(BASES))
    demand = BASE_DEMAND + rng.integers(-1, 2, size=len(POINTS))
    supply = np.maximum(supply, 1).astype(float)
    demand = np.maximum(demand, 1).astype(float)
    # если после шума бригад не хватит даже на +20% спроса, докидываем на самую большую базу
    need = float(np.ceil(demand.sum() * 1.2))
    if supply.sum() < need:
        supply[int(np.argmax(supply))] += need - supply.sum()

    hours = np.round(rng.uniform(0.4, 3.2, size=(len(BASES), len(POINTS))), 2)
    # лимит 2..4 бригады на дорогу: задача остаётся допустимой, часть дорог можно забить
    cap = rng.integers(2, 5, size=(len(BASES), len(POINTS))).astype(float)
    return supply, demand, hours, cap


def save(seed=SEED):
    DATA.mkdir(parents=True, exist_ok=True)
    supply, demand, hours, cap = build_arrays(seed)

    pd.DataFrame({"base": BASES, "crews": supply}).to_csv(DATA / "bases.csv", index=False)
    pd.DataFrame({"point": POINTS, "need": demand}).to_csv(DATA / "points.csv", index=False)

    arcs = []
    for i, base in enumerate(BASES):
        for j, point in enumerate(POINTS):
            arcs.append(
                {
                    "base": base,
                    "point": point,
                    "hours": hours[i, j],
                    "cap": cap[i, j],
                }
            )
    pd.DataFrame(arcs).to_csv(DATA / "arcs.csv", index=False)

    meta = {
        "N": N_STUDENT,
        "Q": Q_GROUP,
        "Y": Y_YEAR,
        "V": VARIANT,
        "seed": seed,
        "note": (
            "Запасы и спрос — базовая таблица плюс целое из {-1, 0, +1}. "
            "Если бригад не хватает на спрос, увеличенный на 20%, разница добавляется "
            "к самой большой базе. Время в пути — uniform(0.4, 3.2), лимит дороги — целое 2, 3 или 4. "
            "Генератор: numpy Generator(seed) в src/generate.py."
        ),
    }
    (DATA / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load():
    bases = pd.read_csv(DATA / "bases.csv")
    points = pd.read_csv(DATA / "points.csv")
    arcs = pd.read_csv(DATA / "arcs.csv")
    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    base_names = bases["base"].tolist()
    point_names = points["point"].tolist()
    hours = np.zeros((len(base_names), len(point_names)))
    cap = np.zeros_like(hours)
    for rec in arcs.itertuples(index=False):
        i = base_names.index(rec.base)
        j = point_names.index(rec.point)
        hours[i, j] = rec.hours
        cap[i, j] = rec.cap
    return {
        "bases": base_names,
        "points": point_names,
        "supply": bases["crews"].to_numpy(dtype=float),
        "demand": points["need"].to_numpy(dtype=float),
        "hours": hours,
        "cap": cap,
        "meta": meta,
    }


if __name__ == "__main__":
    save()
