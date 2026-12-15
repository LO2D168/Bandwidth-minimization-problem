"""Native CPLEX API: build sparse rows in batches, without DOcplex overhead."""

import time

import cplex

if __package__:
    from .mip_common import constraint_rows, solve_components, variable_data
else:
    from mip_common import constraint_rows, solve_components, variable_data


def _solve_component(component, *, time_limit, threads, focus, formulation,
                     seed, log, environment):
    started = time.perf_counter()
    with cplex.Cplex() as model:
        if not log:
            model.set_log_stream(None)
            model.set_results_stream(None)
            model.set_warning_stream(None)
        model.parameters.threads.set(threads)
        model.parameters.mip.tolerances.mipgap.set(0.)
        model.parameters.mip.tolerances.absmipgap.set(0.)
        model.parameters.emphasis.mip.set({"balanced": 0, "feasibility": 1, "bound": 3}[focus])
        model.parameters.randomseed.set(seed)
        lb, ub, types, start = variable_data(component, formulation)
        objective = [0.] * len(lb)
        objective[len(component.vertices)] = 1.
        model.variables.add(obj=objective, lb=lb, ub=ub, types=types)
        model.objective.set_sense(model.objective.sense.minimize)
        expressions, senses, rhs_values = [], [], []
        for columns, values, sense, rhs in constraint_rows(component, formulation):
            expressions.append(cplex.SparsePair(ind=columns, val=values))
            senses.append(sense)
            rhs_values.append(rhs)
            if len(expressions) == 2048:
                model.linear_constraints.add(lin_expr=expressions, senses="".join(senses), rhs=rhs_values)
                expressions, senses, rhs_values = [], [], []
        if expressions:
            model.linear_constraints.add(lin_expr=expressions, senses="".join(senses), rhs=rhs_values)
        model.MIP_starts.add(cplex.SparsePair(ind=list(range(len(start))), val=start),
                             model.MIP_starts.effort_level.check_feasibility)
        build_time = time.perf_counter() - started
        if build_time >= time_limit:
            return {"status": "TIME_LIMIT", "labels": None, "best_bound": component.lower_bound,
                    "build_time": build_time, "solve_time": 0., "nodes": 0}
        model.parameters.timelimit.set(time_limit - build_time)
        solve_started = model.get_time()
        model.solve()
        solve_time = model.get_time() - solve_started
        solution = model.solution
        code = solution.get_status()
        codes = solution.status
        status = ("OPTIMAL" if code in {codes.MIP_optimal, codes.optimal_tolerance} else
                  "TIME_LIMIT" if code in {codes.MIP_time_limit_feasible, codes.MIP_time_limit_infeasible} else
                  "INFEASIBLE" if code == codes.MIP_infeasible else
                  "UNBOUNDED" if code == codes.MIP_unbounded else
                  "INF_OR_UNBD" if code == codes.MIP_infeasible_or_unbounded else
                  "INTERRUPTED" if code in {codes.MIP_abort_feasible, codes.MIP_abort_infeasible} else
                  f"CPLEX_STATUS_{code}")
        values = solution.get_values(0, len(component.vertices) - 1) if solution.is_primal_feasible() else None
        bound = solution.MIP.get_best_objective()
        return {"status": status,
                "labels": {u: int(round(value)) for u, value in enumerate(values, 1)} if values else None,
                "best_bound": bound if abs(bound) < cplex.infinity else component.lower_bound,
                "build_time": build_time, "solve_time": solve_time,
                "nodes": solution.progress.get_num_nodes_processed()}


def solve_bmp_cplex(n, adj, time_limit=3600, *, threads=1, focus="balanced",
                    formulation="assignment", seed=0, prepared=None, log=False):
    return solve_components(n, adj, _solve_component, time_limit=time_limit,
                            threads=threads, focus=focus, formulation=formulation,
                            seed=seed, prepared=prepared, log=log)
