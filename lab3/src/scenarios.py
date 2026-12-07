"""MILP, релаксация, сценарии, жадный выбор точек и рост размера."""

import time

import numpy as np

from check import check_plan
from generate import arcs_of, make_arrays
from model import build
from solver import solve_model


def solve_case(data, budget=None, required=None, m_mode="tight", integer=True, fix_y=None, log_path=None):
    built = build(data, budget=budget, required=required, m_mode=m_mode, fix_y=fix_y)
    integer_idx = None
    if integer and fix_y is None:
        integer_idx = range(built["n"])
    t0 = time.perf_counter()
    result = solve_model(
        built["costs"],
        built["lower"],
        built["upper"],
        built["rows"],
        sense="min",
        log_path=log_path,
        integer=integer_idx,
    )
    result["seconds"] = time.perf_counter() - t0
    result["built"] = built
    if result["optimal"] and integer:
        result["check"] = check_plan(data, built, result["x"], claimed_obj=result["obj"])
    else:
        result["check"] = None
    return result


def greedy(data):
    """Закрываем сначала дешёвые точки с маленькой выручкой. Переток потом досчитывает ЛП."""
    t0 = time.perf_counter()
    n = len(data["names"])
    order = sorted(range(n), key=lambda i: (data["revenue"][i], data["close_cost"][i]))
    y = np.zeros(n)
    spent = 0.0
    saved = 0.0
    closed_in = {d: 0 for d in range(len(data["sizes"]))}
    for i in order:
        if saved >= data["required_savings"] - 1e-6:
            break
        d = int(data["district"][i])
        if closed_in[d] + 1 >= data["sizes"][d]:
            continue
        if spent + data["close_cost"][i] > data["budget"] + 1e-6:
            continue
        y[i] = 1.0
        spent += data["close_cost"][i]
        saved += data["rent"][i]
        closed_in[d] += 1
    seconds = time.perf_counter() - t0
    if saved < data["required_savings"] - 1e-6:
        return {"feasible": False, "y": y, "obj": None, "seconds": seconds, "saved": saved}
    refined = solve_case(data, integer=False, fix_y=y)
    return {
        "feasible": bool(refined["optimal"]),
        "y": y,
        "obj": refined["obj"],
        "seconds": seconds + refined["seconds"],
        "saved": saved,
        "status": refined["status"],
    }


def integrality_gap(milp_obj, lp_obj):
    if milp_obj is None or lp_obj is None:
        return None
    denom = abs(milp_obj)
    if denom < 1e-6:
        return abs(milp_obj - lp_obj)
    return (milp_obj - lp_obj) / denom


def run_main(data, out_dir):
    base = solve_case(data, log_path=out_dir / "solver_base.log")
    relax = solve_case(data, integer=False, log_path=out_dir / "solver_relax.log")
    huge_relax = solve_case(data, integer=False, m_mode="huge", log_path=out_dir / "solver_huge_m.log")
    huge_milp = solve_case(data, integer=True, m_mode="huge", log_path=out_dir / "solver_huge_m_milp.log")

    deficit = solve_case(
        data,
        budget=data["budget"] * 0.8,
        log_path=out_dir / "solver_deficit.log",
    )
    stress = solve_case(
        data,
        budget=data["budget"] * 0.8,
        required=data["required_savings"] * 1.2,
        log_path=out_dir / "solver_stress.log",
    )
    greedy_res = greedy(data)
    return {
        "base": base,
        "relax": relax,
        "huge_relax": huge_relax,
        "huge_milp": huge_milp,
        "deficit": deficit,
        "stress": stress,
        "greedy": greedy_res,
        "gap": integrality_gap(base["obj"], relax["obj"]),
        "huge_gap": integrality_gap(base["obj"], huge_relax["obj"]),
    }


def scale_curve(seed):
    rows = []
    for n in (10, 20, 40):
        data = make_arrays(n, seed)
        data["arcs"] = arcs_of(data["district"])
        milp = solve_case(data, integer=True)
        relax = solve_case(data, integer=False)
        rows.append(
            {
                "n": n,
                "milp_seconds": milp["seconds"],
                "milp_status": milp["status"],
                "milp_obj": milp["obj"],
                "mip_gap": milp["mip_gap"],
                "nodes": milp["mip_nodes"],
                "lp_obj": relax["obj"],
                "lp_seconds": relax["seconds"],
                "integrality_gap": integrality_gap(milp["obj"], relax["obj"]),
            }
        )
    return rows
