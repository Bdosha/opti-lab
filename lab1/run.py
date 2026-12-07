"""Один запуск: данные, три сценария, двойственная, диапазоны, файлы в output/."""

import json
import sys
from pathlib import Path

import pandas as pd

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB / "src"))

from dual import solve_dual  # noqa: E402
from generate import load, save  # noqa: E402
from plots import save_plan, save_shadows  # noqa: E402
from scenarios import run_scenarios  # noqa: E402
from sensitivity import collect, finite, spot_check  # noqa: E402
from solver import INF  # noqa: E402

OUT = LAB / "output"


def fmt_bound(value):
    if not finite(value):
        return None
    return round(float(value), 4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    save()
    data = load()
    pack = run_scenarios(data, OUT)
    base = pack["base"]

    dual = solve_dual(data, log_path=OUT / "solver_dual.log")
    products_range, rows_range = collect(data, base["ranging"])
    probe = spot_check(data, products_range, base["x"])

    # почему нули: цена ресурсов из двойственной не покрывается прибылью
    n_res = len(data["resources"])
    y = dual["y_resource"]
    reduced = []
    for i, name in enumerate(data["products"]):
        resource_cost = float(data["use"][:, i] @ y)
        reduced.append(
            {
                "product": name,
                "profit": float(data["profit"][i]),
                "resource_cost": round(resource_cost, 4),
                "gap": round(float(data["profit"][i]) - resource_cost, 4),
                "x": round(float(base["x"][i]), 6),
            }
        )

    plan = pd.DataFrame(
        {
            "product": data["products"],
            "units": base["x"],
            "profit_per_unit_rub": data["profit"],
            "profit_total_rub": base["x"] * data["profit"],
            "demand_units": data["demand"],
        }
    )
    plan.to_csv(OUT / "solution.csv", index=False)

    shadow_rows = []
    for i, name in enumerate(data["resources"]):
        shadow_rows.append(
            {
                "constraint": name,
                "unit": data["units"][i],
                "stock": data["stock"][i],
                "spent": pack["base"]["check"]["spent"][i],
                "shadow_rub": base["row_dual"][i],
            }
        )
    for i, name in enumerate(data["products"]):
        shadow_rows.append(
            {
                "constraint": f"спрос {name}",
                "unit": "шт",
                "stock": data["demand"][i],
                "spent": base["x"][i],
                "shadow_rub": base["row_dual"][n_res + i],
            }
        )
    pd.DataFrame(shadow_rows).to_csv(OUT / "shadow_prices.csv", index=False)

    scenario_rows = []
    for key, title in (("base", "базовый"), ("deficit", "дефицит"), ("stress", "стресс")):
        item = pack[key]
        row = {
            "scenario": title,
            "status": item["status"],
            "obj_rub": item["obj"],
            "check_ok": None if item["check"] is None else item["check"]["ok"],
        }
        for i, name in enumerate(data["resources"]):
            row[f"stock_{name}"] = item["stock"][i]
        if item["optimal"]:
            for i, name in enumerate(data["products"]):
                row[f"x_{name}"] = item["x"][i]
        scenario_rows.append(row)
    pd.DataFrame(scenario_rows).to_csv(OUT / "scenarios.csv", index=False)

    pd.DataFrame(base["check"]["lines"]).to_csv(OUT / "check.csv", index=False)

    sens_prod = pd.DataFrame(products_range)
    sens_prod["down_finite"] = sens_prod["down"].map(fmt_bound)
    sens_prod["up_finite"] = sens_prod["up"].map(fmt_bound)
    sens_prod.to_csv(OUT / "sensitivity_profit.csv", index=False)
    pd.DataFrame(rows_range).to_csv(OUT / "sensitivity_rhs.csv", index=False)

    save_plan(data["products"], base["x"], OUT / "plan.png")
    save_shadows(data["resources"], base["row_dual"][:n_res], OUT / "shadows.png")

    # двойственные переменные спроса тоже в таблицу
    dual_table = pd.DataFrame(
        {
            "name": data["resources"] + [f"спрос {p}" for p in data["products"]],
            "dual": dual["x"],
            "primal_shadow": base["row_dual"],
        }
    )
    dual_table.to_csv(OUT / "dual_solution.csv", index=False)

    summary = {
        "meta": data["meta"],
        "profit": data["profit"].tolist(),
        "demand": data["demand"].tolist(),
        "stock": data["stock"].tolist(),
        "units": data["units"],
        "resources": data["resources"],
        "products": data["products"],
        "use": data["use"].tolist(),
        "base": public_case(base),
        "deficit": public_case(pack["deficit"]),
        "stress": public_case(pack["stress"]),
        "compare": pack["compare"],
        "conflict": pack["conflict"],
        "dual_obj": dual["obj"],
        "dual_status": dual["status"],
        "obj_gap_primal_dual": None
        if dual["obj"] is None
        else abs(dual["obj"] - base["obj"]),
        "reduced": reduced,
        "profit_ranges": [
            {**item, "down": fmt_bound(item["down"]), "up": fmt_bound(item["up"])}
            for item in products_range
        ],
        "rhs_ranges": [
            {**item, "down": fmt_bound(item["down"]), "up": fmt_bound(item["up"])}
            for item in rows_range
        ],
        "spot_check": probe,
        "check_ok": base["check"]["ok"],
    }
    # numpy types
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    print(json.dumps(_preview(summary), ensure_ascii=False, indent=2))


def public_case(case):
    out = {
        "status": case["status"],
        "status_text": case["status_text"],
        "obj": case["obj"],
        "simplex_iters": case["simplex_iters"],
        "stock": case["stock"].tolist(),
        "check_ok": None if case["check"] is None else case["check"]["ok"],
        "check_obj": None if case["check"] is None else case["check"]["obj"],
    }
    if case["optimal"]:
        out["x"] = case["x"].tolist()
        out["row_dual"] = case["row_dual"].tolist()
        out["spent"] = case["check"]["spent"].tolist()
    return out


def _preview(summary):
    return {
        "obj": summary["base"]["obj"],
        "x": dict(zip(summary["products"], summary["base"]["x"])),
        "shadows": dict(zip(summary["resources"], summary["base"]["row_dual"][:4])),
        "deficit_obj": summary["deficit"]["obj"],
        "stress_status": summary["stress"]["status"],
        "stress_obj": summary["stress"]["obj"],
        "compare": summary["compare"],
        "dual_gap": summary["obj_gap_primal_dual"],
        "spot": summary["spot_check"],
        "reduced": summary["reduced"],
        "check": summary["check_ok"],
    }


def _json_default(obj):
    if isinstance(obj, float):
        return obj
    try:
        import numpy as np

        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass
    if obj == INF:
        return None
    raise TypeError(type(obj))


if __name__ == "__main__":
    main()
