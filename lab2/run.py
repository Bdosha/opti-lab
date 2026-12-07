"""Один запуск лабы 2."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB / "src"))

from generate import load, save  # noqa: E402
from plots import save_network  # noqa: E402
from scenarios import run_scenarios  # noqa: E402

OUT = LAB / "output"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    save()
    data = load()
    pack = run_scenarios(data, OUT)
    base = pack["base"]
    flow = base["check"]["flow"]

    rows = []
    n_b = len(data["bases"])
    n_p = len(data["points"])
    cap_dual_offset = n_b + n_p
    for i, base_name in enumerate(data["bases"]):
        for j, point in enumerate(data["points"]):
            dual = float(base["row_dual"][cap_dual_offset + i * n_p + j])
            rows.append(
                {
                    "base": base_name,
                    "point": point,
                    "hours": data["hours"][i, j],
                    "cap": data["cap"][i, j],
                    "flow": flow[i, j],
                    "saturated": bool(flow[i, j] >= data["cap"][i, j] - 1e-6),
                    "cap_shadow": dual,
                }
            )
    arcs = pd.DataFrame(rows)
    arcs.to_csv(OUT / "solution.csv", index=False)
    pd.DataFrame(base["check"]["lines"]).to_csv(OUT / "check.csv", index=False)

    scenario_rows = []
    for key, title in (
        ("base", "базовый"),
        ("closed", "отказ дуги"),
        ("growth", "спрос +20%"),
    ):
        item = pack[key]
        scenario_rows.append(
            {
                "scenario": title,
                "status": item["status"],
                "obj_hours": item["obj"],
                "check_ok": None if item["check"] is None else item["check"]["ok"],
            }
        )
    scenario_rows.append(
        {
            "scenario": "жадный",
            "status": "feasible" if pack["greedy"]["feasible"] else "не закрыл спрос",
            "obj_hours": pack["greedy"]["obj"],
            "check_ok": pack["greedy"]["feasible"],
        }
    )
    pd.DataFrame(scenario_rows).to_csv(OUT / "scenarios.csv", index=False)

    save_network(data, flow, OUT / "network.png")

    supply_dual = base["row_dual"][:n_b]
    demand_dual = base["row_dual"][n_b : n_b + n_p]
    saturated = arcs[arcs["saturated"]].sort_values("cap_shadow")

    gap = None
    if pack["greedy"]["feasible"] and base["obj"]:
        gap = (pack["greedy"]["obj"] - base["obj"]) / base["obj"]

    damage = None
    if pack["closed"]["optimal"] and base["obj"] is not None:
        damage = pack["closed"]["obj"] - base["obj"]

    summary = {
        "meta": data["meta"],
        "bases": data["bases"],
        "points": data["points"],
        "supply": data["supply"].tolist(),
        "demand": data["demand"].tolist(),
        "hours": data["hours"].tolist(),
        "cap": data["cap"].tolist(),
        "base_obj": base["obj"],
        "base_status": base["status"],
        "base_status_text": base["status_text"],
        "check_ok": base["check"]["ok"],
        "iters": base["simplex_iters"],
        "flow": flow.tolist(),
        "sent": base["check"]["sent"].tolist(),
        "supply_shadow": supply_dual.tolist(),
        "demand_shadow": demand_dual.tolist(),
        "busiest": pack["busiest"],
        "closed_status": pack["closed"]["status"],
        "closed_status_text": pack["closed"]["status_text"],
        "closed_obj": pack["closed"]["obj"],
        "closed_check": None if pack["closed"]["check"] is None else pack["closed"]["check"]["ok"],
        "damage_hours": damage,
        "growth_status": pack["growth"]["status"],
        "growth_status_text": pack["growth"]["status_text"],
        "growth_obj": pack["growth"]["obj"],
        "growth_demand": (data["demand"] * 1.2).tolist(),
        "growth_check": None if pack["growth"]["check"] is None else pack["growth"]["check"]["ok"],
        "greedy_obj": pack["greedy"]["obj"],
        "greedy_feasible": pack["greedy"]["feasible"],
        "greedy_unmet": pack["greedy"]["unmet"],
        "greedy_gap": gap,
        "saturated": saturated.to_dict(orient="records"),
        "positive_flow": arcs[arcs["flow"] > 1e-6].to_dict(orient="records"),
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_default),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "obj": summary["base_obj"],
                "check": summary["check_ok"],
                "busiest": summary["busiest"],
                "closed": [summary["closed_status"], summary["closed_obj"], summary["damage_hours"]],
                "growth": [summary["growth_status"], summary["growth_obj"]],
                "greedy": [summary["greedy_feasible"], summary["greedy_obj"], summary["greedy_gap"]],
                "n_saturated": len(summary["saturated"]),
                "supply_shadow": dict(zip(data["bases"], np.round(supply_dual, 3))),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


if __name__ == "__main__":
    main()
