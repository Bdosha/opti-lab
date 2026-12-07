"""Проверка плана без солвера. Только числа и NumPy."""

import numpy as np

TOL = 1e-7


def check_plan(data, x, stock=None, demand=None, claimed_obj=None):
    use = data["use"]
    stock = data["stock"] if stock is None else np.asarray(stock, dtype=float)
    demand = data["demand"] if demand is None else np.asarray(demand, dtype=float)
    x = np.asarray(x, dtype=float)
    spent = use @ x
    obj = float(data["profit"] @ x)

    resource_ok = spent <= stock + TOL
    demand_ok = x <= demand + TOL
    nonneg_ok = bool(np.all(x >= -TOL))
    ok = bool(resource_ok.all() and demand_ok.all() and nonneg_ok)

    obj_gap = None if claimed_obj is None else abs(obj - float(claimed_obj))
    obj_ok = True if obj_gap is None else bool(obj_gap <= 1e-4)

    lines = []
    for name, unit, got, limit, good in zip(
        data["resources"], data["units"], spent, stock, resource_ok
    ):
        lines.append(
            {
                "check": name,
                "left": round(float(got), 6),
                "right": round(float(limit), 6),
                "unit": unit,
                "ok": bool(good),
            }
        )
    for name, got, limit, good in zip(data["products"], x, demand, demand_ok):
        lines.append(
            {
                "check": f"спрос {name}",
                "left": round(float(got), 6),
                "right": round(float(limit), 6),
                "unit": "шт",
                "ok": bool(good),
            }
        )
    lines.append(
        {
            "check": "x >= 0",
            "left": round(float(x.min()), 6),
            "right": 0.0,
            "unit": "шт",
            "ok": bool(nonneg_ok),
        }
    )
    lines.append(
        {
            "check": "прибыль",
            "left": round(obj, 4),
            "right": None if claimed_obj is None else round(float(claimed_obj), 4),
            "unit": "руб",
            "ok": obj_ok,
        }
    )
    return {
        "ok": ok and obj_ok,
        "obj": obj,
        "spent": spent,
        "lines": lines,
    }
