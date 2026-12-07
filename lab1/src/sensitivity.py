"""Диапазоны, в которых базис не меняется. Звёздочка 2."""

import numpy as np

from model import primal_bounds, primal_rows
from solver import INF, solve_model


def finite(value):
    if value is None:
        return False
    if abs(value) >= INF / 10:
        return False
    return True


def collect(data, ranging):
    """Интервалы по прибыли изделий и по правым частям."""
    products = []
    for i, name in enumerate(data["products"]):
        products.append(
            {
                "name": name,
                "profit": float(data["profit"][i]),
                "down": float(ranging["cost_dn"][i]),
                "up": float(ranging["cost_up"][i]),
            }
        )

    rows = []
    # запасы
    for i, name in enumerate(data["resources"]):
        rows.append(
            {
                "name": name,
                "kind": "запас",
                "now": float(data["stock"][i]),
                "unit": data["units"][i],
                "down": float(ranging["row_dn"][i]),
                "up": float(ranging["row_up"][i]),
            }
        )
    n_res = len(data["resources"])
    for i, name in enumerate(data["products"]):
        rows.append(
            {
                "name": f"спрос {name}",
                "kind": "спрос",
                "now": float(data["demand"][i]),
                "unit": "шт",
                "down": float(ranging["row_dn"][n_res + i]),
                "up": float(ranging["row_up"][n_res + i]),
            }
        )
    return products, rows


def same_plan(x, y, tol=1e-5):
    return bool(np.allclose(x, y, atol=tol, rtol=0))


def spot_check(data, products, base_x):
    """
    Берём одно изделие с конечным коридором прибыли и ставим прибыль внутрь коридора.
    Выпуск не должен измениться: для коэффициента цели вершина та же.
    """
    picked = None
    for item in products:
        if finite(item["down"]) and finite(item["up"]) and item["up"] - item["down"] > 1:
            # текущая прибыль должна лежать внутри, иначе коридор вырожден
            if item["down"] + 1 < item["profit"] < item["up"] - 1:
                picked = item
                break
    if picked is None:
        return {"checked": False, "reason": "нет изделия с нормальным коридором прибыли"}

    i = data["products"].index(picked["name"])
    trial_profit = data["profit"].copy()
    mid = 0.5 * (picked["profit"] + picked["up"])
    # не встаём на саму границу
    if abs(mid - picked["up"]) < 1:
        mid = picked["profit"] + 0.5 * (picked["up"] - picked["profit"]) * 0.5
    trial_profit[i] = mid

    rows, _ = primal_rows(data)
    lower, upper = primal_bounds(data)
    result = solve_model(trial_profit, lower, upper, rows, sense="max")
    return {
        "checked": True,
        "product": picked["name"],
        "trial_profit": float(mid),
        "optimal": result["optimal"],
        "same_x": bool(result["optimal"] and same_plan(base_x, result["x"])),
        "obj": result["obj"],
    }
