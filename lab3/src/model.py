"""MILP закрытия точек. y = 1, если точку закрываем."""

import numpy as np

from solver import INF


def row(lower, upper, idx, val):
    return {"lower": float(lower), "upper": float(upper), "idx": list(idx), "val": [float(v) for v in val]}


def big_m_vector(data, mode="tight"):
    if mode == "tight":
        return data["revenue"].astype(float).copy()
    if mode == "huge":
        return np.full(len(data["names"]), 1_000_000.0)
    raise ValueError(mode)


def build(data, budget=None, required=None, m_mode="tight", fix_y=None):
    n = len(data["names"])
    arcs = data["arcs"]
    revenue = data["revenue"]
    rent = data["rent"]
    close_cost = data["close_cost"]
    absorb = data["absorb"]
    budget = data["budget"] if budget is None else float(budget)
    required = data["required_savings"] if required is None else float(required)
    big_m = big_m_vector(data, m_mode)

    # переменные: y_0..y_{n-1}, затем z по дугам
    n_var = n + len(arcs)
    costs = np.zeros(n_var)
    costs[:n] = revenue
    costs[n:] = -1.0
    lower = np.zeros(n_var)
    upper = np.full(n_var, INF)
    upper[:n] = 1.0
    if fix_y is not None:
        fix_y = np.asarray(fix_y, dtype=float)
        lower[:n] = fix_y
        upper[:n] = fix_y

    rows = []
    names = []

    for a, (i, j) in enumerate(arcs):
        z = n + a
        # z <= M_i * y_i
        rows.append(row(-INF, 0.0, [i, z], [-big_m[i], 1.0]))
        names.append(f"bigM:{data['names'][i]}->{data['names'][j]}")
        # z <= absorb_j * (1 - y_j)
        rows.append(row(-INF, absorb[j], [j, z], [absorb[j], 1.0]))
        names.append(f"приём:{data['names'][j]} от {data['names'][i]}")

    for i in range(n):
        outgoing = [n + a for a, (src, _) in enumerate(arcs) if src == i]
        if not outgoing:
            continue
        rows.append(row(-INF, revenue[i], outgoing, np.ones(len(outgoing))))
        names.append(f"выручка:{data['names'][i]}")

    rows.append(row(-INF, budget, range(n), close_cost))
    names.append("бюджет")
    rows.append(row(required, INF, range(n), rent))
    names.append("экономия аренды")

    for d, size in enumerate(data["sizes"]):
        members = [i for i in range(n) if int(data["district"][i]) == d]
        rows.append(row(-INF, size - 1, members, np.ones(len(members))))
        names.append(f"район:{data['district_names'][d]}")

    return {
        "costs": costs,
        "lower": lower,
        "upper": upper,
        "rows": rows,
        "names": names,
        "big_m": big_m,
        "budget": budget,
        "required": required,
        "n": n,
        "arcs": arcs,
    }
