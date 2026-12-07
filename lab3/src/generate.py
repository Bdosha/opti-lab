"""12 точек, 4 района. Для кривой масштаба тот же генератор, меняется только число точек."""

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
BASE_N = 12


def district_of(n):
    """Группы по 3 точки. Хвост, если он есть, забирает последняя группа, но не оставляем район из одной точки."""
    sizes = []
    left = n
    while left > 0:
        if left <= 3 or left == 4:
            sizes.append(left)
            break
        sizes.append(3)
        left -= 3
    owners = []
    for d, size in enumerate(sizes):
        owners.extend([d] * size)
    return np.asarray(owners, dtype=int), sizes


def make_arrays(n, seed=SEED):
    rng = np.random.default_rng(seed)
    # Для другого n берём тот же seed, но генератор просто рисует больше чисел.
    # Базовый отчёт — это n=12. Масштаб 10/20/40 живёт отдельно и в базовые csv не пишется.
    revenue = rng.integers(80, 401, size=n).astype(float) * 1000
    rent = rng.integers(25, 121, size=n).astype(float) * 1000
    close_cost = rng.integers(80, 351, size=n).astype(float) * 1000
    absorb = np.round(revenue * 0.15, -2)
    district, sizes = district_of(n)
    names = [f"точка {i + 1}" for i in range(n)]
    district_names = [f"район {d + 1}" for d in range(len(sizes))]
    required_savings, budget, seed_set = _targets(revenue, rent, close_cost, district, sizes)
    return {
        "names": names,
        "district": district,
        "district_names": district_names,
        "sizes": sizes,
        "revenue": revenue,
        "rent": rent,
        "close_cost": close_cost,
        "absorb": absorb,
        "required_savings": required_savings,
        "budget": budget,
        "seed_set": seed_set,
    }


def _targets(revenue, rent, close_cost, district, sizes):
    """
    Сначала прикидываем разумный набор закрытий: низкая выручка на рубль аренды,
    в районе остаётся хотя бы одна точка. От этого набора берём план по аренде и бюджет.
    Сам набор в модель не подставляется, это только способ выбрать правые части.
    """
    score = revenue / np.maximum(rent, 1.0)
    order = list(np.argsort(score))
    closed_in = {d: 0 for d in range(len(sizes))}
    picked = []
    saved = 0.0
    need = 0.28 * float(rent.sum())
    for i in order:
        d = int(district[i])
        if closed_in[d] + 1 >= sizes[d]:
            continue
        picked.append(int(i))
        closed_in[d] += 1
        saved += float(rent[i])
        if saved >= need and len(picked) >= 2:
            break
    if not picked:
        picked = [int(order[0])]
        saved = float(rent[picked[0]])
    # 0.90 и 1.02 подобраны так, чтобы базовый бюджет ещё вмещал хороший набор,
    # а минус 20% к бюджету уже заставлял закрывать другие точки.
    required = float(np.round(saved * 0.90, -3))
    budget = float(np.round(close_cost[picked].sum() * 1.02, -3))
    return required, budget, picked


def arcs_of(district):
    arcs = []
    n = len(district)
    for i in range(n):
        for j in range(n):
            if i != j and district[i] == district[j]:
                arcs.append((i, j))
    return arcs


def save(seed=SEED, n=BASE_N):
    DATA.mkdir(parents=True, exist_ok=True)
    data = make_arrays(n, seed)
    frame = pd.DataFrame(
        {
            "store": data["names"],
            "district": [data["district_names"][d] for d in data["district"]],
            "revenue_rub": data["revenue"],
            "rent_rub": data["rent"],
            "close_cost_rub": data["close_cost"],
            "absorb_rub": data["absorb"],
        }
    )
    frame.to_csv(DATA / "stores.csv", index=False)
    limits = {
        "required_savings_rub": data["required_savings"],
        "budget_rub": data["budget"],
        "seed_set": data["seed_set"],
    }
    pd.DataFrame([limits]).to_csv(DATA / "limits.csv", index=False)
    meta = {
        "N": N_STUDENT,
        "Q": Q_GROUP,
        "Y": Y_YEAR,
        "V": VARIANT,
        "seed": seed,
        "n": n,
        "note": (
            "Выручка, аренда и стоимость закрытия — целые тысячи рублей из numpy Generator(seed). "
            "Точка может принять чужих покупателей на 15% своей выручки. "
            "Переток только внутри района. "
            "План экономии и бюджет считаются от чернового набора закрытий "
            "(низкая выручка на рубль аренды, в районе остаётся одна точка): "
            "экономия = 0.90 от аренды этого набора, бюджет = 1.02 от стоимости закрытия. "
            "Черновой набор в оптимизацию не передаётся."
        ),
    }
    (DATA / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def load():
    stores = pd.read_csv(DATA / "stores.csv")
    limits = pd.read_csv(DATA / "limits.csv").iloc[0]
    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    district_names = []
    district = []
    for name in stores["district"]:
        if name not in district_names:
            district_names.append(name)
        district.append(district_names.index(name))
    district = np.asarray(district, dtype=int)
    sizes = [int(np.sum(district == d)) for d in range(len(district_names))]
    data = {
        "names": stores["store"].tolist(),
        "district": district,
        "district_names": district_names,
        "sizes": sizes,
        "revenue": stores["revenue_rub"].to_numpy(dtype=float),
        "rent": stores["rent_rub"].to_numpy(dtype=float),
        "close_cost": stores["close_cost_rub"].to_numpy(dtype=float),
        "absorb": stores["absorb_rub"].to_numpy(dtype=float),
        "required_savings": float(limits["required_savings_rub"]),
        "budget": float(limits["budget_rub"]),
        "meta": meta,
    }
    data["arcs"] = arcs_of(district)
    return data


if __name__ == "__main__":
    save()
