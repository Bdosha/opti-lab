"""Баланс вершин и лимиты дуг. Солвер не используется."""

import numpy as np

TOL = 1e-7


def flow_matrix(x, n_b, n_p):
    return np.asarray(x, dtype=float).reshape(n_b, n_p)


def check_flow(data, x, cap=None, demand=None, claimed_obj=None):
    cap = data["cap"] if cap is None else np.asarray(cap, dtype=float)
    demand = data["demand"] if demand is None else np.asarray(demand, dtype=float)
    flow = flow_matrix(x, len(data["bases"]), len(data["points"]))
    sent = flow.sum(axis=1)
    got = flow.sum(axis=0)
    obj = float((flow * data["hours"]).sum())

    supply_ok = sent <= data["supply"] + TOL
    demand_ok = np.abs(got - demand) <= TOL
    nonneg_ok = bool(np.all(flow >= -TOL))
    cap_ok = flow <= cap + TOL
    ok = bool(supply_ok.all() and demand_ok.all() and nonneg_ok and cap_ok.all())

    obj_gap = None if claimed_obj is None else abs(obj - float(claimed_obj))
    obj_ok = True if obj_gap is None else bool(obj_gap <= 1e-4)

    lines = []
    for name, left, right, good in zip(data["bases"], sent, data["supply"], supply_ok):
        lines.append(
            {"check": f"запас {name}", "left": round(float(left), 6), "right": round(float(right), 6), "ok": bool(good)}
        )
    for name, left, right, good in zip(data["points"], got, demand, demand_ok):
        lines.append(
            {"check": f"спрос {name}", "left": round(float(left), 6), "right": round(float(right), 6), "ok": bool(good)}
        )
    for i, base in enumerate(data["bases"]):
        for j, point in enumerate(data["points"]):
            good = bool(flow[i, j] <= cap[i, j] + TOL and flow[i, j] >= -TOL)
            if flow[i, j] > 1e-8 or not good:
                lines.append(
                    {
                        "check": f"лимит {base}->{point}",
                        "left": round(float(flow[i, j]), 6),
                        "right": round(float(cap[i, j]), 6),
                        "ok": good,
                    }
                )
    lines.append(
        {
            "check": "человеко-часы",
            "left": round(obj, 4),
            "right": None if claimed_obj is None else round(float(claimed_obj), 4),
            "ok": obj_ok,
        }
    )
    return {"ok": ok and obj_ok, "obj": obj, "flow": flow, "sent": sent, "got": got, "lines": lines}
