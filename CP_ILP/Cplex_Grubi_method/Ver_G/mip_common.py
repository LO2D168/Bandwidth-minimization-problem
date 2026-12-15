"""Identical BMP formulations and budgets for the independent solvers."""

import math
import time

if __package__:
    from .bmp_graph import graph_edges
    from .cal_bound import prepare_graph
    from .check_labeling import check_bmp_labeling
else:
    from bmp_graph import graph_edges
    from cal_bound import prepare_graph
    from check_labeling import check_bmp_labeling


MAX_THREADS = 3
FOCUSES = ("balanced", "feasibility", "bound")
FORMULATIONS = ("order", "assignment")


def validate_options(time_limit, threads, focus, formulation):
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit must be finite and positive")
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= MAX_THREADS:
        raise ValueError(f"threads must be an integer in 1..{MAX_THREADS}")
    if focus not in FOCUSES or formulation not in FORMULATIONS:
        raise ValueError("Unknown focus or formulation")


def variable_data(component, formulation):
    n = len(component.vertices)
    lb = [1.] * n + [float(component.lower_bound)]
    ub = [float(n)] * n + [float(component.upper_bound)]
    start = [float(component.initial[u]) for u in range(1, n + 1)] + [float(component.upper_bound)]
    if formulation == "order":
        start.extend(float(component.initial[u] < component.initial[v])
                     for u in range(1, n + 1) for v in range(u + 1, n + 1))
    else:
        start.extend(float(component.initial[u] == p)
                     for u in range(1, n + 1) for p in range(1, n + 1))
    extra = len(start) - n - 1
    return lb + [0.] * extra, ub + [1.] * extra, "I" * (n + 1) + "B" * extra, start


def constraint_rows(component, formulation):
    """Yield (columns, coefficients, sense, RHS), without symmetry cuts."""
    n = len(component.vertices)
    z = n
    if formulation == "order":
        edges = set(component.edges)
        column = n + 1
        for u in range(1, n + 1):
            for v in range(u + 1, n + 1):
                # Edge distance is already <= UB, so UB+1 suffices there.
                big_m = component.upper_bound + 1 if (u, v) in edges else n
                yield [u - 1, v - 1, column], [1., -1., float(big_m)], "L", float(big_m - 1)
                yield [u - 1, v - 1, column], [-1., 1., -float(big_m)], "L", -1.
                column += 1
    else:
        for u in range(n):
            columns = list(range(n + 1 + u * n, n + 1 + (u + 1) * n))
            yield columns, [1.] * n, "E", 1.
            yield [u] + columns, [1.] + [-float(p) for p in range(1, n + 1)], "E", 0.
        for p in range(n):
            yield [n + 1 + u * n + p for u in range(n)], [1.] * n, "E", 1.
    for u, v in component.edges:
        yield [u - 1, v - 1, z], [1., -1., -1.], "L", 0.
        yield [u - 1, v - 1, z], [-1., 1., -1.], "L", 0.


def solve_components(n, adj, backend, *, time_limit=3600, threads=1,
                     focus="balanced", formulation="assignment", seed=0,
                     prepared=None, log=False, environment=None):
    validate_options(time_limit, threads, focus, formulation)
    started = time.perf_counter()
    if prepared is None:
        prepared = prepare_graph(n, adj, heuristic_seconds=min(0.25, time_limit * .02), seed=seed)
    elif prepared.n != n or prepared.edges != tuple(sorted(graph_edges(n, adj))):
        raise ValueError("Prepared graph does not match input vertices and edges")
    remaining = float(time_limit)
    labels = {}
    offset = 0
    bound = prepared.lower_bound
    build_time = solve_time = nodes = 0.
    component_statuses = []
    used_fallback = False
    components = prepared.components
    for i, component in enumerate(components):
        upper = component.upper_bound
        lower = component.lower_bound
        chosen = component.initial
        if upper <= bound:
            status = "BOUND_PROOF" if upper == lower else "DOMINATED_COMPONENT"
        elif remaining <= 0:
            status = "TIME_LIMIT"
            used_fallback = True
        else:
            # Each solver owns its budget. Disconnected components share it.
            weights = [len(c.vertices) ** 2 for c in components[i:]
                       if c.upper_bound > bound]
            budget = remaining * len(component.vertices) ** 2 / sum(weights)
            result = backend(component, time_limit=budget, threads=threads,
                             focus=focus, formulation=formulation, seed=seed,
                             log=log, environment=environment)
            if result["status"] in {"INFEASIBLE", "UNBOUNDED", "INF_OR_UNBD", "NUMERIC"}:
                raise RuntimeError(f"Unexpected solver status {result['status']} for a feasible BMP model")
            chosen = result["labels"] or component.initial
            used_fallback |= result["labels"] is None
            lower = max(lower, result["best_bound"])
            bound = max(bound, lower)
            build_time += result["build_time"]
            solve_time += result["solve_time"]
            remaining = max(0., remaining - result["build_time"] - result["solve_time"])
            nodes += result["nodes"]
            status = result["status"]
            local_adj = [[] for _ in range(len(component.vertices) + 1)]
            for u, v in component.edges:
                local_adj[u].append(v)
                local_adj[v].append(u)
            if not check_bmp_labeling(len(component.vertices), local_adj, chosen)[0]:
                raise RuntimeError("Solver returned an invalid permutation")
        labels.update({u: offset + chosen[j] for j, u in enumerate(component.vertices, 1)})
        offset += len(component.vertices)
        component_statuses.append(status)
    ok, objective = check_bmp_labeling(n, adj, labels)
    if not ok:
        raise RuntimeError("Component assembly returned an invalid BMP labeling")
    # Bandwidth is integral; round the lower bound using solver tolerances.
    bound = max(prepared.lower_bound, math.ceil(bound - 1e-6))
    if bound > objective:
        raise RuntimeError("Solver lower bound exceeds the checked incumbent")
    status = "OPTIMAL" if bound == objective else (
        "TIME_LIMIT" if "TIME_LIMIT" in component_statuses else "FEASIBLE")
    return {"status": status, "objective": objective, "labels": labels,
            "best_bound": bound, "gap": (objective - bound) / max(1, objective),
            "runtime": time.perf_counter() - started, "build_time": build_time,
            "solve_time": solve_time, "nodes": int(nodes), "threads": threads,
            "formulation": formulation, "component_statuses": component_statuses,
            "used_heuristic_fallback": used_fallback}
