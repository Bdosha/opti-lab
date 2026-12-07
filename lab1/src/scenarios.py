"""База, дефицит одного ресурса и стресс по двум ресурсам."""

import numpy as np

from check import check_plan
from model import primal_bounds, primal_rows
from solver import solve_model


def solve_case(data, stock, log_path=None):
    rows, names = primal_rows(data, stock=stock)
    lower, upper = primal_bounds(data)
    result = solve_model(
        data["profit"], lower, upper, rows, sense="max", log_path=log_path
    )
    result["row_names"] = names
    result["stock"] = np.asarray(stock, dtype=float)
    if result["optimal"]:
        result["check"] = check_plan(
            data, result["x"], stock=stock, claimed_obj=result["obj"]
        )
    else:
        result["check"] = None
    return result


def binding_order(result):
    """Ресурсы по убыванию теневой цены. Первые len(resources) строк — запасы."""
    dual = result["row_dual"][: len(result["stock"])]
    return list(np.argsort(-dual))


def run_scenarios(data, out_dir):
    base = solve_case(data, data["stock"], log_path=out_dir / "solver_base.log")
    order = binding_order(base)
    first = int(order[0])
    second = int(order[1])

    deficit_stock = data["stock"].copy()
    deficit_stock[first] *= 0.8
    deficit = solve_case(data, deficit_stock, log_path=out_dir / "solver_deficit.log")

    stress_stock = data["stock"].copy()
    stress_stock[first] *= 0.8
    stress_stock[second] *= 0.8
    stress = solve_case(data, stress_stock, log_path=out_dir / "solver_stress.log")

    dual = float(base["row_dual"][first])
    delta = float(deficit_stock[first] - data["stock"][first])
    predicted = float(base["obj"] + dual * delta)
    compare = {
        "resource_index": first,
        "resource": data["resources"][first],
        "second_index": second,
        "second": data["resources"][second],
        "shadow": dual,
        "delta_stock": delta,
        "predicted_obj": predicted,
        "actual_obj": deficit["obj"],
        "prediction_gap": None
        if deficit["obj"] is None
        else abs(predicted - deficit["obj"]),
    }

    conflict = None
    if not stress["optimal"]:
        conflict = explain_conflict(data, stress_stock, first, second, out_dir)

    return {
        "base": base,
        "deficit": deficit,
        "stress": stress,
        "compare": compare,
        "conflict": conflict,
    }


def explain_conflict(data, stress_stock, first, second, out_dir):
    """Какое из двух ужесточений ломает план. Третье прогон — уже диагностика."""
    notes = []
    for kept, restored in ((first, second), (second, first)):
        trial = data["stock"].copy()
        trial[kept] = stress_stock[kept]
        # restored stays at the original stock
        result = solve_case(data, trial, log_path=out_dir / f"solver_diag_{restored}.log")
        notes.append(
            {
                "tight": data["resources"][kept],
                "restored": data["resources"][restored],
                "status": result["status"],
                "optimal": result["optimal"],
                "obj": result["obj"],
            }
        )
    return notes
