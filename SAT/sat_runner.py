"""Shared execution of Algorithms 1 and 2. Encoding modules stay variant-specific."""

import argparse
from contextlib import contextmanager
import csv
import math
import multiprocessing as mp
from pathlib import Path
import signal
import time


@contextmanager
def encoding_budget(deadline):
    """Interrupt a large CNF build even before the first solver call."""
    def expired(*_):
        raise TimeoutError("CNF construction timed out")

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def optimize(n, m, adj, limit, *, encoding, bounds, check, solve, incremental):
    """Return the last verified incumbent, including when no SAT call finishes."""
    started = time.monotonic()
    deadline = started + limit
    labels = bounds.rcm_labeling(n, adj)
    best = ub = bounds.bandwidth(adj, labels)
    lb = bounds.find_lowerbound(n, adj)
    clauses = variables = 0
    solver = None

    def result(status, error=""):
        return dict(Num_ver=n, Num_edge=m, Num_clause=clauses, Num_var=variables,
                    UB=ub, Result=best, Status=status, Runtime=round(time.monotonic() - started, 4),
                    Labels=labels[1:], Error=error)

    try:
        for b in range(ub, lb - 1, -1):
            with encoding_budget(deadline):
                if incremental:
                    if solver is None:
                        clauses, variables, solver = encoding.label_condition(n, adj, ub)
                    clauses = encoding.add_constraint(n, b, adj, clauses, solver)
                else:
                    # Release the previous solver before allocating the next CNF.
                    solver = None
                    count, size, solver = encoding.label_condition(n, adj, b)
                    clauses += count
                    variables += size

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return result("TIME_OUT")
            status, sat, model = solve(solver, remaining)
            if status == "Time_Out":
                return result("TIME_OUT")
            if status == "Memory_Out":
                return result("MEMORY_OUT", str(model))
            if status != "On_Time" or sat is None:
                return result("SOLVER_ERROR", str(model or "Solver returned unknown"))
            if not sat:
                # An UNSAT result must close the gap to a known feasible labeling.
                if best != b + 1:
                    return result("SOLVER_ERROR", f"UNSAT at {b} contradicts incumbent {best}")
                return result("OPTIMIZE" if time.monotonic() <= deadline else "TIME_OUT")
            candidate, valid = check(n, m, adj, b, model)
            if not valid:
                return result("INVALID_SOLUTION", f"Invalid model at bound {b}")
            value = bounds.bandwidth(adj, candidate)
            if value > b or value < lb:
                return result("INVALID_SOLUTION", f"Bandwidth {value} outside [{lb}, {b}]")
            if time.monotonic() > deadline:
                return result("TIME_OUT")
            if value <= best:
                best, labels = value, candidate
            del model
        return result("OPTIMIZE")
    except TimeoutError:
        return result("TIME_OUT")
    except MemoryError:
        return result("MEMORY_OUT", "Insufficient memory building or solving the formula")


def run(*, encoding, bounds, check, solve, read, instances, incremental, output, argv=None):
    parser = argparse.ArgumentParser(description="BMP SAT experiment (Linux / WSL, one thread)")
    parser.add_argument("--instances", nargs="+", default=instances, help="Matrix Market files")
    parser.add_argument("--time-limit", type=float, default=3600, help="Seconds per graph including CNF")
    parser.add_argument("--output", type=Path, default=Path(output), help="New CSV file")
    args = parser.parse_args(argv)
    if not math.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("time limit must be finite and positive")
    if "fork" not in mp.get_all_start_methods() or not hasattr(signal, "setitimer"):
        parser.error("Run under Linux or WSL. Algorithm 2 needs a forked copy of CryptoMiniSat.")
    if args.output.exists():
        parser.error("Output exists. Choose a new --output to preserve the earlier run.")
    failed = False
    fields = ["Id", "Problem", "Num_ver", "Num_edge", "Num_clause", "Num_var",
              "UB", "Result", "Status", "Runtime", "Labels", "Error"]
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, filename in enumerate(args.instances):
            try:
                n, m, adj = read(filename)
            except (OSError, ValueError) as exc:
                row = dict(Status="INPUT_ERROR", Error=str(exc))
            else:
                row = optimize(n, m, adj, args.time_limit, encoding=encoding, bounds=bounds,
                               check=check, solve=solve, incremental=incremental)
            writer.writerow(dict(Id=i, Problem=filename, **row))
            stream.flush()
            print(filename, row["Status"], row.get("Result"), row["Error"], flush=True)
            failed |= row["Status"] in {"INPUT_ERROR", "INVALID_SOLUTION", "SOLVER_ERROR"}
    return int(failed)
