"""Сценарии сети и жадный разбор «сначала короткая дорога»."""

import numpy as np

from check import check_flow
from model import build
from solver import solve_model


def solve_case(data, cap=None, demand=None, log_path=None):
    built = build(data, cap=cap, demand=demand)
    result = solve_model(
        built["costs"],
        built["lower"],
        built["upper"],
        built["rows"],
        sense="min",
        log_path=log_path,
    )
    result["names"] = built["names"]
    result["kinds"] = built["kinds"]
    result["cap"] = built["cap"]
    result["demand"] = built["demand"]
    if result["optimal"]:
        result["check"] = check_flow(
            data,
            result["x"],
            cap=built["cap"],
            demand=built["demand"],
            claimed_obj=result["obj"],
        )
    else:
        result["check"] = None
    return result


def busiest_arc(flow, cap):
    util = np.divide(flow, cap, out=np.zeros_like(flow), where=cap > 0)
    # сначала доля загрузки, при равенстве — сам поток
    score = util * 1000 + flow
    flat = int(np.argmax(score))
    i, j = divmod(flat, flow.shape[1])
    return i, j, float(util[i, j]), float(flow[i, j])


def greedy(data, cap=None, demand=None):
    cap = data["cap"] if cap is None else np.asarray(cap, dtype=float)
    demand = data["demand"] if demand is None else np.asarray(demand, dtype=float)
    hours = data["hours"]
    n_b, n_p = hours.shape
    order = sorted(
        ((hours[i, j], i, j) for i in range(n_b) for j in range(n_p)),
        key=lambda item: (item[0], item[1], item[2]),
    )
    left_s = data["supply"].astype(float).copy()
    left_d = demand.astype(float).copy()
    flow = np.zeros_like(hours)
    for _, i, j in order:
        send = min(left_s[i], left_d[j], cap[i, j])
        if send <= 0:
            continue
        flow[i, j] = send
        left_s[i] -= send
        left_d[j] -= send
    unmet = float(left_d.sum())
    return {
        "flow": flow,
        "obj": float((flow * hours).sum()),
        "unmet": unmet,
        "feasible": unmet <= 1e-7,
    }


def run_scenarios(data, out_dir):
    base = solve_case(data, log_path=out_dir / "solver_base.log")
    flow = base["check"]["flow"]
    i, j, util, amount = busiest_arc(flow, data["cap"])

    closed_cap = data["cap"].copy()
    closed_cap[i, j] = 0.0
    closed = solve_case(data, cap=closed_cap, log_path=out_dir / "solver_closed.log")

    grown = data["demand"] * 1.2
    growth = solve_case(data, demand=grown, log_path=out_dir / "solver_demand.log")

    greedy_base = greedy(data)
    return {
        "base": base,
        "closed": closed,
        "growth": growth,
        "greedy": greedy_base,
        "busiest": {
            "i": i,
            "j": j,
            "base": data["bases"][i],
            "point": data["points"][j],
            "util": util,
            "flow": amount,
            "cap": float(data["cap"][i, j]),
            "hours": float(data["hours"][i, j]),
        },
    }
