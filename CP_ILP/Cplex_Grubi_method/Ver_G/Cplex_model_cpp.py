import math
import time

from docplex.cp.model import CpoModel
from docplex.cp.modeler import abs_of

if __package__:
    from .bmp_graph import graph_edges, bandwidth
else:
    from bmp_graph import graph_edges, bandwidth


def solve_bmp_cp(n, adj, time_limit=3600):
    started = time.perf_counter()
    edges = graph_edges(n, adj)
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit must be positive")
    mdl = CpoModel(name="bmp_cp")

    x = {i: mdl.integer_var(min=1, max=n, name=f"label_{i}") for i in range(1, n + 1)}
    z = mdl.integer_var(min=0, max=n - 1, name="bandwidth")

    mdl.add(mdl.all_diff(list(x.values())))
    for u, v in sorted(edges):
        mdl.add(abs_of(x[u] - x[v]) <= z)

    mdl.add(mdl.minimize(z))

    build_time = time.perf_counter() - started
    if build_time >= time_limit:
        return {"status": "TIME_LIMIT", "objective": None, "labels": None,
                "build_time": build_time, "solve_time": 0.}
    solve_started = time.perf_counter()
    sol = mdl.solve(TimeLimit=time_limit - build_time, LogVerbosity="Quiet",
                    WarningLevel=0, Workers=1)
    solve_time = time.perf_counter() - solve_started
    if sol is None:
        raise RuntimeError("CP Optimizer returned no solve status")
    labels = None
    if sol.is_solution():
        labels = {i: int(sol[x[i]]) for i in range(1, n + 1)}
    status = str(sol.get_solve_status()).upper()
    if status == "INFEASIBLE":
        raise RuntimeError("Unexpected infeasibility for the BMP model")
    if status != "OPTIMAL" and sol.get_stop_cause() == "SearchStoppedByLimit":
        status = "TIME_LIMIT"
    return {"status": status, "objective": bandwidth(labels, edges) if labels else None,
            "labels": labels, "build_time": build_time, "solve_time": solve_time}
