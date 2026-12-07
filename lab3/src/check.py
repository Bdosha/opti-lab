"""Проверка целого плана, включая связки big-M. Солвер не зовём."""

import numpy as np

TOL = 1e-7
BIN_TOL = 1e-6


def split_solution(data, built, x):
    n = built["n"]
    y = np.asarray(x[:n], dtype=float)
    z = np.zeros((n, n))
    for a, (i, j) in enumerate(built["arcs"]):
        z[i, j] = x[n + a]
    return y, z


def check_plan(data, built, x, claimed_obj=None):
    y, z = split_solution(data, built, x)
    revenue = data["revenue"]
    n = len(y)
    lost = float(revenue @ y - z.sum())

    binary_ok = bool(np.all(np.minimum(np.abs(y), np.abs(y - 1.0)) <= BIN_TOL))
    nonneg_z = bool(np.all(z >= -TOL))
    big_m_ok = True
    receive_ok = True
    for i, j in built["arcs"]:
        if z[i, j] > built["big_m"][i] * y[i] + TOL:
            big_m_ok = False
        if z[i, j] > data["absorb"][j] * (1.0 - y[j]) + TOL:
            receive_ok = False
    outflow_ok = True
    for i in range(n):
        if z[i].sum() > revenue[i] + TOL:
            outflow_ok = False
    budget_ok = bool(data["close_cost"] @ y <= built["budget"] + TOL)
    savings_ok = bool(data["rent"] @ y >= built["required"] - TOL)
    district_ok = True
    district_lines = []
    for d, size in enumerate(data["sizes"]):
        members = data["district"] == d
        closed = float(y[members].sum())
        good = closed <= (size - 1) + TOL
        district_ok = district_ok and good
        district_lines.append(
            {
                "check": f"район {data['district_names'][d]}",
                "left": round(closed, 6),
                "right": size - 1,
                "ok": bool(good),
            }
        )

    obj_gap = None if claimed_obj is None else abs(lost - float(claimed_obj))
    obj_ok = True if obj_gap is None else bool(obj_gap <= 1e-2)

    lines = [
        {"check": "y почти 0/1", "left": round(float(np.max(np.minimum(np.abs(y), np.abs(y - 1)))), 8), "right": 0.0, "ok": binary_ok},
        {"check": "z >= 0", "left": round(float(z.min()) if z.size else 0.0, 6), "right": 0.0, "ok": nonneg_z},
        {"check": "big-M", "left": None, "right": None, "ok": big_m_ok},
        {"check": "приём открытой точкой", "left": None, "right": None, "ok": receive_ok},
        {"check": "переток не больше выручки", "left": None, "right": None, "ok": outflow_ok},
        {"check": "бюджет", "left": round(float(data["close_cost"] @ y), 2), "right": built["budget"], "ok": budget_ok},
        {"check": "экономия аренды", "left": round(float(data["rent"] @ y), 2), "right": built["required"], "ok": savings_ok},
        *district_lines,
        {
            "check": "потеря выручки",
            "left": round(lost, 4),
            "right": None if claimed_obj is None else round(float(claimed_obj), 4),
            "ok": obj_ok,
        },
    ]
    ok = all(line["ok"] for line in lines)
    return {
        "ok": ok,
        "obj": lost,
        "y": y,
        "z": z,
        "closed": [data["names"][i] for i in range(n) if y[i] > 0.5],
        "lines": lines,
    }
