"""Один запуск лабы 3."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB / "src"))

from generate import SEED, load, save  # noqa: E402
from plots import save_closures, save_scale  # noqa: E402
from scenarios import run_main, scale_curve  # noqa: E402

OUT = LAB / "output"


def closed_vector(data, case):
    if not case["optimal"] or case["check"] is None:
        return [0] * len(data["names"])
    y = case["check"]["y"]
    return [1 if value > 0.5 else 0 for value in y]


def case_public(case):
    out = {
        "status": case["status"],
        "status_text": case["status_text"],
        "obj": case["obj"],
        "seconds": case["seconds"],
        "mip_gap": case["mip_gap"],
        "nodes": case["mip_nodes"],
        "iters": case["simplex_iters"],
    }
    if case["check"] is not None:
        out["check_ok"] = case["check"]["ok"]
        out["closed"] = case["check"]["closed"]
        out["y"] = case["check"]["y"].tolist()
    else:
        out["check_ok"] = None
        out["closed"] = None
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    save()
    data = load()
    pack = run_main(data, OUT)
    curve = scale_curve(SEED)

    base = pack["base"]
    y = base["check"]["y"]
    z = base["check"]["z"]
    plan = pd.DataFrame(
        {
            "store": data["names"],
            "district": [data["district_names"][d] for d in data["district"]],
            "closed": (y > 0.5).astype(int),
            "revenue_rub": data["revenue"],
            "rent_rub": data["rent"],
            "close_cost_rub": data["close_cost"],
            "transferred_out_rub": z.sum(axis=1),
            "received_rub": z.sum(axis=0),
        }
    )
    plan.to_csv(OUT / "solution.csv", index=False)
    pd.DataFrame(base["check"]["lines"]).to_csv(OUT / "check.csv", index=False)

    scenario_rows = []
    for key, title, budget_scale, save_scale_k in (
        ("base", "базовый", 1.0, 1.0),
        ("deficit", "дефицит", 0.8, 1.0),
        ("stress", "стресс", 0.8, 1.2),
    ):
        item = pack[key]
        scenario_rows.append(
            {
                "scenario": title,
                "status": item["status"],
                "lost_revenue_rub": item["obj"],
                "budget_rub": data["budget"] * budget_scale,
                "required_savings_rub": data["required_savings"] * save_scale_k,
                "closed": "" if item["check"] is None else ", ".join(item["check"]["closed"]),
                "check_ok": None if item["check"] is None else item["check"]["ok"],
            }
        )
    pd.DataFrame(scenario_rows).to_csv(OUT / "scenarios.csv", index=False)
    pd.DataFrame(curve).to_csv(OUT / "scale.csv", index=False)

    series = [
        ("база", closed_vector(data, pack["base"])),
        ("дефицит", closed_vector(data, pack["deficit"])),
        ("стресс", closed_vector(data, pack["stress"])),
    ]
    # если сценарий не сошёлся, нули на графике только путают — пропускаем такие
    series = [item for item in series if sum(item[1]) > 0 or item[0] == "база"]
    save_closures(data["names"], series, OUT / "closures.png")
    save_scale(curve, OUT / "scale.png")

    relax_y = None
    if pack["relax"]["optimal"]:
        relax_y = pack["relax"]["x"][: len(data["names"])].tolist()

    summary = {
        "meta": data["meta"],
        "names": data["names"],
        "district_names": data["district_names"],
        "district": data["district"].tolist(),
        "revenue": data["revenue"].tolist(),
        "rent": data["rent"].tolist(),
        "close_cost": data["close_cost"].tolist(),
        "absorb": data["absorb"].tolist(),
        "budget": data["budget"],
        "required_savings": data["required_savings"],
        "base": case_public(base),
        "relax_obj": pack["relax"]["obj"],
        "relax_status": pack["relax"]["status"],
        "relax_y": relax_y,
        "gap": pack["gap"],
        "huge_lp_obj": pack["huge_relax"]["obj"],
        "huge_milp_obj": pack["huge_milp"]["obj"],
        "huge_gap": pack["huge_gap"],
        "huge_milp_status": pack["huge_milp"]["status"],
        "deficit": case_public(pack["deficit"]),
        "stress": case_public(pack["stress"]),
        "greedy": {
            "feasible": pack["greedy"]["feasible"],
            "obj": pack["greedy"]["obj"],
            "seconds": pack["greedy"]["seconds"],
            "saved": pack["greedy"]["saved"],
            "closed": [data["names"][i] for i, flag in enumerate(pack["greedy"]["y"]) if flag > 0.5],
        },
        "scale": curve,
        "transfers": [
            {
                "from": data["names"][i],
                "to": data["names"][j],
                "rub": float(z[i, j]),
            }
            for i in range(len(data["names"]))
            for j in range(len(data["names"]))
            if z[i, j] > 1.0
        ],
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_default),
        encoding="utf-8",
    )
    greedy_gap = None
    if pack["greedy"]["feasible"] and base["obj"] not in (None, 0):
        greedy_gap = (pack["greedy"]["obj"] - base["obj"]) / abs(base["obj"])
    print(
        json.dumps(
            {
                "base": summary["base"]["obj"],
                "closed": summary["base"]["closed"],
                "check": summary["base"]["check_ok"],
                "lp": summary["relax_obj"],
                "gap": summary["gap"],
                "huge_lp": summary["huge_lp_obj"],
                "huge_milp": summary["huge_milp_obj"],
                "deficit": [summary["deficit"]["status"], summary["deficit"]["obj"], summary["deficit"]["closed"]],
                "stress": [summary["stress"]["status"], summary["stress"]["obj"], summary["stress"]["closed"]],
                "greedy": summary["greedy"],
                "greedy_gap": greedy_gap,
                "scale": curve,
            },
            ensure_ascii=False,
            indent=2,
            default=_default,
        )
    )


def _default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


if __name__ == "__main__":
    main()
