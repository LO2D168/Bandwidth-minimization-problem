"""Two persistent spawned processes, one per solver, with independent results."""

import atexit
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import ExitStack
import multiprocessing
import os
import time

if __package__:
    from .mip_common import MAX_THREADS, validate_options
else:
    from mip_common import MAX_THREADS, validate_options


_GUROBI_ENV = None


def solve_job(solver_name, n, adj, prepared, options):
    global _GUROBI_ENV
    started = time.perf_counter()
    timestamp = time.time()
    try:
        if prepared.upper_bound == prepared.lower_bound:
            if __package__:
                from .mip_common import solve_components
            else:
                from mip_common import solve_components
            result = solve_components(n, adj, None, prepared=prepared, **options)
        elif solver_name == "gurobi":
            if __package__:
                from .gurobi_model import solve_bmp_gurobi
            else:
                from gurobi_model import solve_bmp_gurobi
            if _GUROBI_ENV is None:
                import gurobipy as gp
                env = gp.Env(empty=True)
                env.setParam("OutputFlag", int(options.get("log", False)))
                env.setParam("ThreadLimit", MAX_THREADS)
                try:
                    env.start()
                except Exception:
                    env.dispose()
                    raise
                _GUROBI_ENV = env
                atexit.register(env.dispose)
            result = solve_bmp_gurobi(n, adj, prepared=prepared,
                                      environment=_GUROBI_ENV, **options)
        else:
            if __package__:
                from .cplex_model import solve_bmp_cplex
            else:
                from cplex_model import solve_bmp_cplex
            result = solve_bmp_cplex(n, adj, prepared=prepared, **options)
    except Exception as exc:
        result = {"status": "SOLVER_ERROR", "objective": None, "labels": None,
                  "error": f"{type(exc).__name__}: {exc}"}
    result.update(worker_pid=os.getpid(), started_at=timestamp,
                  finished_at=time.time(), runtime=time.perf_counter() - started)
    return result


class ParallelSolvers:
    def __enter__(self):
        self._stack = ExitStack()
        context = multiprocessing.get_context("spawn")
        self._pools = {
            name: self._stack.enter_context(ProcessPoolExecutor(max_workers=1, mp_context=context))
            for name in ("gurobi", "cplex")
        }
        return self

    def submit(self, n, adj, prepared, options, *, solver_names=None):
        validate_options(options["time_limit"], options["threads"],
                         options["focus"], options["formulation"])
        futures = {}
        names = tuple(self._pools) if solver_names is None else tuple(solver_names)
        if any(name not in self._pools for name in names) or len(set(names)) != len(names):
            raise ValueError("solver_names must contain distinct gurobi/cplex entries")
        # Submit both jobs before waiting. Never cancel the other solver when
        # one finishes or proves optimal; each gets its full search budget.
        for name in names:
            pool = self._pools[name]
            try:
                future = pool.submit(solve_job, name, n, adj, prepared, options)
            except Exception as exc:
                future = Future()
                future.set_exception(exc)
            futures[future] = name
        return futures

    def __exit__(self, *args):
        return self._stack.__exit__(*args)
