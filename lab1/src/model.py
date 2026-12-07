"""Прямая и двойственная модели цеха."""

import numpy as np

from solver import INF


def row(lower, upper, idx, val):
    return {"lower": lower, "upper": upper, "idx": list(idx), "val": list(val)}


def primal_rows(data, stock=None, demand=None):
    """max прибыль. Запасы и потолки спроса — отдельные строки, чтобы у них были теневые цены."""
    use = data["use"]
    stock = data["stock"] if stock is None else np.asarray(stock, dtype=float)
    demand = data["demand"] if demand is None else np.asarray(demand, dtype=float)
    n = len(data["products"])
    rows = []
    names = []
    for r, limit in enumerate(stock):
        rows.append(row(-INF, float(limit), range(n), use[r]))
        names.append(data["resources"][r])
    for i, cap in enumerate(demand):
        rows.append(row(-INF, float(cap), [i], [1.0]))
        names.append(f"спрос:{data['products'][i]}")
    return rows, names


def primal_bounds(data):
    n = len(data["products"])
    return np.zeros(n), np.full(n, INF)


def dual_problem(data):
    """
    Прямая: max c x, Use x <= stock, x <= demand, x >= 0.
    Двойственная: min stock·y + demand·u
    при Use^T y + u >= c, y >= 0, u >= 0.
    """
    use = data["use"]
    profit = data["profit"]
    stock = data["stock"]
    demand = data["demand"]
    n_res, n_prod = use.shape
    # переменные: y[0:n_res], u[n_res:]
    costs = np.concatenate([stock, demand])
    lower = np.zeros(n_res + n_prod)
    upper = np.full(n_res + n_prod, INF)
    rows = []
    names = []
    for i in range(n_prod):
        idx = list(range(n_res)) + [n_res + i]
        val = list(use[:, i]) + [1.0]
        rows.append(row(float(profit[i]), INF, idx, val))
        names.append(data["products"][i])
    return costs, lower, upper, rows, names
