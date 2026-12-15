import time

import gurobipy as gp
from gurobipy import GRB

if __package__:
    from .mip_common import constraint_rows, solve_components, validate_options, variable_data
else:
    from mip_common import constraint_rows, solve_components, validate_options, variable_data


def _solve_component(component, *, time_limit, threads, focus, formulation,
                     seed, log, environment):
    started = time.perf_counter()
    with gp.Model("bmp_gurobi", env=environment) as model:
        model.Params.OutputFlag = int(log)
        model.Params.Threads = threads
        model.Params.MIPGap = 0
        model.Params.MIPGapAbs = 0
        model.Params.MIPFocus = {"balanced": 0, "feasibility": 1, "bound": 3}[focus]
        model.Params.Seed = seed
        lb, ub, types, start = variable_data(component, formulation)
        variables = list(model.addVars(len(lb), lb=lb, ub=ub, vtype=list(types)).values())
        model.setAttr(GRB.Attr.Start, variables, start)
        model.setObjective(variables[len(component.vertices)], GRB.MINIMIZE)
        for columns, values, sense, rhs in constraint_rows(component, formulation):
            model.addLConstr(gp.LinExpr(values, [variables[j] for j in columns]),
                             GRB.LESS_EQUAL if sense == "L" else GRB.EQUAL, rhs)
        model.update()
        build_time = time.perf_counter() - started
        if build_time >= time_limit:
            return {"status": "TIME_LIMIT", "labels": None, "best_bound": component.lower_bound,
                    "build_time": build_time, "solve_time": 0., "nodes": 0}
        model.Params.TimeLimit = time_limit - build_time
        model.optimize()
        statuses = {GRB.OPTIMAL: "OPTIMAL", GRB.TIME_LIMIT: "TIME_LIMIT",
                    GRB.INFEASIBLE: "INFEASIBLE", GRB.UNBOUNDED: "UNBOUNDED",
                    GRB.INF_OR_UNBD: "INF_OR_UNBD", GRB.NUMERIC: "NUMERIC",
                    GRB.INTERRUPTED: "INTERRUPTED", GRB.SUBOPTIMAL: "SUBOPTIMAL"}
        bound = model.ObjBound
        return {"status": statuses.get(model.Status, f"GUROBI_STATUS_{model.Status}"),
                "labels": {u: int(round(variables[u - 1].X))
                           for u in range(1, len(component.vertices) + 1)} if model.SolCount else None,
                "best_bound": bound if abs(bound) < GRB.INFINITY else component.lower_bound,
                "build_time": build_time, "solve_time": model.Runtime, "nodes": model.NodeCount}


def solve_bmp_gurobi(n, adj, time_limit=3600, *, threads=1, focus="balanced",
                     formulation="assignment", seed=0, prepared=None, log=False,
                     environment=None):
    validate_options(time_limit, threads, focus, formulation)
    kwargs = dict(time_limit=time_limit, threads=threads, focus=focus,
                  formulation=formulation, seed=seed, prepared=prepared, log=log)
    if environment is not None:
        return solve_components(n, adj, _solve_component, environment=environment, **kwargs)
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", int(log))
        env.setParam("ThreadLimit", 3)
        env.start()
        return solve_components(n, adj, _solve_component, environment=env, **kwargs)
