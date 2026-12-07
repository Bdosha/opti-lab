"""Двойственная задача к плану цеха. Звёздочка 1."""

from model import dual_problem
from solver import solve_model


def solve_dual(data, log_path=None):
    costs, lower, upper, rows, names = dual_problem(data)
    result = solve_model(costs, lower, upper, rows, sense="min", log_path=log_path)
    n_res = len(data["resources"])
    if result["optimal"]:
        result["y_resource"] = result["x"][:n_res]
        result["u_demand"] = result["x"][n_res:]
    result["names"] = names
    return result
