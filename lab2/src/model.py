"""Транспортная ЛП: человеко-часы, балансы и лимиты дорог."""

import numpy as np

from solver import INF


def row(lower, upper, idx, val):
    return {"lower": float(lower), "upper": float(upper), "idx": list(idx), "val": list(val)}


def arc_index(i, j, n_points):
    return i * n_points + j


def build(data, cap=None, demand=None):
    bases = data["bases"]
    points = data["points"]
    n_b = len(bases)
    n_p = len(points)
    cap = data["cap"] if cap is None else np.asarray(cap, dtype=float)
    demand = data["demand"] if demand is None else np.asarray(demand, dtype=float)
    supply = data["supply"]
    hours = data["hours"]

    n = n_b * n_p
    costs = hours.reshape(-1)
    lower = np.zeros(n)
    upper = np.full(n, INF)

    rows = []
    names = []
    kinds = []

    for i, name in enumerate(bases):
        idx = [arc_index(i, j, n_p) for j in range(n_p)]
        rows.append(row(-INF, supply[i], idx, np.ones(n_p)))
        names.append(f"запас:{name}")
        kinds.append("supply")

    for j, name in enumerate(points):
        idx = [arc_index(i, j, n_p) for i in range(n_b)]
        rows.append(row(demand[j], demand[j], idx, np.ones(n_b)))
        names.append(f"спрос:{name}")
        kinds.append("demand")

    for i in range(n_b):
        for j in range(n_p):
            rows.append(row(-INF, cap[i, j], [arc_index(i, j, n_p)], [1.0]))
            names.append(f"лимит:{bases[i]}->{points[j]}")
            kinds.append("cap")

    return {
        "costs": costs,
        "lower": lower,
        "upper": upper,
        "rows": rows,
        "names": names,
        "kinds": kinds,
        "cap": cap,
        "demand": demand,
    }
