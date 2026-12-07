"""Тонкая обёртка над HiGHS. Модель сюда приходит уже числами."""

from pathlib import Path

import highspy
import numpy as np

INF = highspy.kHighsInf

STATUS_RU = {
    "kOptimal": "optimal: план найден, лучше при этих ограничениях не бывает",
    "kInfeasible": "infeasible: ограничения друг с другом не сходятся, допустимого плана нет",
    "kUnbounded": "unbounded: цель можно улучшать без конца, какое-то ограничение забыли",
    "kUnboundedOrInfeasible": "unbounded or infeasible: модель либо противоречива, либо не ограничена",
    "kTimeLimit": "time limit: солвер остановился по времени, до оптимума мог не дойти",
    "kIterationLimit": "iteration limit: упёрлись в лимит итераций",
}


def status_text(name):
    return STATUS_RU.get(name, name)


def solve_model(
    costs,
    col_lower,
    col_upper,
    rows,
    sense="max",
    log_path=None,
    integer=None,
):
    """rows: список словарей lower, upper, idx, val."""
    costs = np.asarray(costs, dtype=float)
    n = int(costs.shape[0])
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.unlink(missing_ok=True)

    h = highspy.Highs()
    h.setOptionValue("log_to_console", False)
    h.setOptionValue("output_flag", log_path is not None)
    h.setOptionValue("presolve", "on")
    # Для чистой ЛП фиксируем симплекс: теневые цены и ranging считаются по базису.
    # В MILP ветвление само вызывает симплекс, опцию solver там не трогаем.
    if not integer:
        h.setOptionValue("solver", "simplex")
    if log_path is not None:
        h.setOptionValue("log_file", str(log_path))

    h.addVars(n, np.asarray(col_lower, dtype=float), np.asarray(col_upper, dtype=float))
    h.changeColsCost(n, np.arange(n, dtype=np.int32), costs)
    if sense == "max":
        h.changeObjectiveSense(highspy.ObjSense.kMaximize)
    else:
        h.changeObjectiveSense(highspy.ObjSense.kMinimize)

    if integer:
        idx = np.asarray(list(integer), dtype=np.int32)
        kinds = np.full(len(idx), highspy.HighsVarType.kInteger)
        h.changeColsIntegrality(len(idx), idx, kinds)

    m = len(rows)
    if m:
        lower = np.array([r["lower"] for r in rows], dtype=float)
        upper = np.array([r["upper"] for r in rows], dtype=float)
        indices = []
        values = []
        starts = []
        cursor = 0
        for r in rows:
            starts.append(cursor)
            indices.extend(int(i) for i in r["idx"])
            values.extend(float(v) for v in r["val"])
            cursor += len(r["idx"])
        h.addRows(
            m,
            lower,
            upper,
            cursor,
            np.asarray(starts, dtype=np.int32),
            np.asarray(indices, dtype=np.int32),
            np.asarray(values, dtype=float),
        )

    h.run()
    model_status = h.getModelStatus()
    info = h.getInfo()
    sol = h.getSolution()
    optimal = model_status == highspy.HighsModelStatus.kOptimal
    result = {
        "status": model_status.name,
        "status_text": status_text(model_status.name),
        "optimal": optimal,
        "obj": float(info.objective_function_value) if optimal else None,
        "x": np.asarray(sol.col_value, dtype=float) if sol.value_valid else None,
        "row_dual": np.asarray(sol.row_dual, dtype=float) if sol.dual_valid else None,
        "col_dual": np.asarray(sol.col_dual, dtype=float) if sol.dual_valid else None,
        "simplex_iters": int(info.simplex_iteration_count),
        "mip_gap": float(info.mip_gap) if integer else None,
        "mip_nodes": int(info.mip_node_count) if integer else None,
        "ranging": None,
    }

    if optimal and not integer:
        range_status, ranging = h.getRanging()
        if range_status == highspy.HighsStatus.kOk and ranging.valid:
            result["ranging"] = {
                "cost_dn": np.asarray(ranging.col_cost_dn.value_[:n], dtype=float),
                "cost_up": np.asarray(ranging.col_cost_up.value_[:n], dtype=float),
                "row_dn": np.asarray(ranging.row_bound_dn.value_[:m], dtype=float),
                "row_up": np.asarray(ranging.row_bound_up.value_[:m], dtype=float),
            }
    return result
