import argparse
from concurrent.futures import as_completed
from contextlib import ExitStack
import csv
import json
import math
from pathlib import Path
import time

if __package__:
    from . import cal_bound, list_instance, read_file
    from .check_labeling import check_bmp_labeling
    from .mip_common import FOCUSES, FORMULATIONS, MAX_THREADS, validate_options
    from .parallel_solvers import ParallelSolvers
else:
    import cal_bound
    import list_instance
    import read_file
    from check_labeling import check_bmp_labeling
    from mip_common import FOCUSES, FORMULATIONS, MAX_THREADS, validate_options
    from parallel_solvers import ParallelSolvers


SOLVERS = {
    "gurobi": ("gurobi_model", "solve_bmp_gurobi"),
    "cplex": ("cplex_model", "solve_bmp_cplex"),
    "cplex_binary": ("cplex_model_binary", "solve_bmp_cplex"),
    "cp": ("Cplex_model_cpp", "solve_bmp_cp"),
}
FIELDS = ["Id", "Problem", "Solver", "Num_ver", "Num_edges", "Heuristic_UB",
          "LowerBound", "Result", "Gap", "Status", "Runtime", "PreprocessTime",
          "BuildTime", "SolveTime", "Nodes", "Threads", "Formulation",
          "WorkerPID", "HeuristicFallback", "Error",
          "TimeLimit", "Focus", "Seed", "HeuristicSeconds"]


def load_solver(solver_name):
    from importlib import import_module
    module, function = SOLVERS[solver_name]
    if __package__:
        module = f"{__package__}.{module}"
    return getattr(import_module(module), function)


def _record_result(row, result, n, adj):
    row.update(Status=result["status"], Runtime=round(result.get("runtime", 0), 4),
               Error=result.get("error", ""), LowerBound=result.get("best_bound"),
               Gap=result.get("gap"), BuildTime=result.get("build_time"),
               SolveTime=result.get("solve_time"), Nodes=result.get("nodes"),
               WorkerPID=result.get("worker_pid"),
               HeuristicFallback=result.get("used_heuristic_fallback", False))
    if result["labels"] is not None:
        ok, value = check_bmp_labeling(n, adj, result["labels"], result["objective"])
        if ok:
            row["Result"] = value
        else:
            row.update(Status="INVALID_SOLUTION", Error="Returned labels failed the BMP checker")
    return row


def _read_saved_rows(path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Cannot resume {path}: unexpected CSV columns; use a new --output")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values())
           or not row["Problem"] or not row["Solver"] or not row["Status"] for row in rows):
        raise ValueError(f"Cannot resume {path}: incomplete CSV row; preserve and repair the file")
    return rows


def _open_saved_output(stack, path, resume):
    populated = resume and path.exists() and path.stat().st_size > 0
    needs_newline = False
    if populated:
        with path.open("rb") as stream:
            stream.seek(-1, 2)
            needs_newline = stream.read(1) not in (b"\n", b"\r")
    stream = stack.enter_context(path.open("a" if resume else "w", newline="", encoding="utf-8"))
    if needs_newline:
        stream.write("\n")
    return stream, populated


def _completed(row, max_vertices):
    if row["Status"] == "SKIPPED_SIZE":
        return max_vertices is not None and int(row["Num_ver"]) > max_vertices
    return row["Status"] not in {"INPUT_ERROR", "SOLVER_ERROR", "INVALID_SOLUTION"} and bool(row["Result"])


def run_all(solver_name="parallel", time_limit=3600, filenames=None, output_path=None,
            max_vertices=400, *, threads=1, focus="balanced", formulation="assignment",
            seed=0, heuristic_seconds=0.25, start_index=0, log=False, resume=True):
    if solver_name not in (*SOLVERS, "parallel"):
        raise ValueError("Unknown solver")
    validate_options(time_limit, threads, focus, formulation)
    if max_vertices is not None and max_vertices < 1:
        raise ValueError("max_vertices must be positive or None")
    if start_index < 0:
        raise ValueError("start_index must be nonnegative")
    if not math.isfinite(heuristic_seconds) or heuristic_seconds < 0:
        raise ValueError("heuristic_seconds must be finite and nonnegative")
    if not isinstance(seed, int) or not 0 <= seed <= 2_000_000_000:
        raise ValueError("seed must be an integer in 0..2000000000")
    if solver_name == "cp":
        threads = 1  # CP Optimizer always uses Workers=1.
    if solver_name == "cplex_binary":
        formulation = "assignment"
    config = dict(Threads=threads, Formulation="cp" if solver_name == "cp" else formulation,
                  TimeLimit=float(time_limit), Focus=focus, Seed=seed,
                  HeuristicSeconds=float(heuristic_seconds))
    filenames = list_instance.list_data if filenames is None else filenames
    output_path = Path(output_path or f"result_{solver_name}_bmp.csv")
    names = ("gurobi", "cplex") if solver_name == "parallel" else (solver_name,)
    options = dict(time_limit=time_limit, threads=threads, focus=focus,
                   formulation=formulation, seed=seed, log=log)
    paths = {"combined": output_path}
    if solver_name == "parallel":
        paths.update({name: output_path.with_name(f"{output_path.stem}_{name}{output_path.suffix}")
                      for name in names})
    # Validate every CSV before opening any output. Never truncate an old run
    # simply because this invocation starts at the default index again.
    saved = {key: _read_saved_rows(path) if resume else [] for key, path in paths.items()}
    existing = list(saved["combined"])
    identities = {tuple(row[field] for field in FIELDS) for row in existing}
    for name in names:
        for row in saved.get(name, []):
            identity = tuple(row[field] for field in FIELDS)
            if identity not in identities:
                existing.append(row)
                identities.add(identity)
    # A timeout only completes the specific configuration that produced it.
    completed = {(row["Problem"], row["Solver"]) for row in existing
                 if _completed(row, max_vertices)
                 and all(row[key] == str(value) for key, value in config.items())}
    results = []
    solve = None
    with ExitStack() as stack:
        output, populated = _open_saved_output(stack, output_path, resume)
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        if not populated:
            writer.writeheader()
        combined_rows = {tuple(row[field] for field in FIELDS) for row in saved["combined"]}
        for row in existing:
            if tuple(row[field] for field in FIELDS) not in combined_rows:
                writer.writerow(row)
        output.flush()
        separate = {}
        if solver_name == "parallel":
            for name in names:
                stream, populated = _open_saved_output(stack, paths[name], resume)
                per_solver = csv.DictWriter(stream, fieldnames=FIELDS)
                if not populated:
                    per_solver.writeheader()
                solver_rows = {tuple(row[field] for field in FIELDS) for row in saved[name]}
                for row in existing:
                    if row["Solver"] == name and tuple(row[field] for field in FIELDS) not in solver_rows:
                        per_solver.writerow(row)
                stream.flush()
                separate[name] = (per_solver, stream)
        solutions, _ = _open_saved_output(stack, output_path.with_suffix(".solutions.jsonl"), resume)
        parallel = stack.enter_context(ParallelSolvers()) if solver_name == "parallel" else None

        def save(row, result=None):
            if result is not None:
                solutions.write(json.dumps({"problem": row["Problem"], "solver": row["Solver"],
                                             "config": config,
                                             **result, "status": row["Status"],
                                             "error": row["Error"]}, ensure_ascii=False) + "\n")
                solutions.flush()
            if separate:
                per_solver, stream = separate[row["Solver"]]
                per_solver.writerow(row)
                stream.flush()
            writer.writerow(row)
            output.flush()
            results.append(row)
            if row["Error"]:
                print(f"[ERROR] {row['Problem']} | solver={row['Solver']} | {row['Error']}", flush=True)
            elif row["Status"] != "SKIPPED_SIZE":
                value = row["Result"] if row["Result"] is not None else "N/A"
                print(f"[DONE] {row['Problem']} | solver={row['Solver']} | status={row['Status']} "
                      f"| BMP={value} | LB={row['LowerBound']} | gap={row['Gap']} "
                      f"| time={row['Runtime']}s", flush=True)

        for idx, filename in enumerate(filenames):
            if idx < start_index:
                continue
            pending = tuple(name for name in names if (str(filename), name) not in completed)
            if not pending:
                print(f"[RESUME] {filename} | already saved for {', '.join(names)}", flush=True)
                continue
            started = time.perf_counter()
            base = dict.fromkeys(FIELDS)
            base.update(Id=idx, Problem=str(filename), Error="", **config)
            try:
                n, num_edges, adj = read_file.read_mtx_to_adj(filename)
                base.update(Num_ver=n, Num_edges=num_edges)
                if max_vertices is not None and n > max_vertices:
                    print(f"[SKIP] {filename} | n={n} > {max_vertices}", flush=True)
                    for name in pending:
                        save(dict(base, Solver=name, Status="SKIPPED_SIZE",
                                  Runtime=round(time.perf_counter() - started, 4)))
                    continue
                active_solver = solver_name if pending == names else ','.join(pending)
                print(f"[RUN] {filename} | n={n} | m={num_edges} | solver={active_solver} "
                      f"| threads={threads}/solver", flush=True)
                prepared = cal_bound.prepare_graph(
                    n, adj, heuristic_seconds=heuristic_seconds, seed=seed)
                base.update(Heuristic_UB=prepared.upper_bound,
                            PreprocessTime=round(time.perf_counter() - started, 4))
            except (OSError, ValueError) as exc:
                for name in pending:
                    save(dict(base, Solver=name, Status="INPUT_ERROR", Error=str(exc),
                              Runtime=round(time.perf_counter() - started, 4)))
                continue
            if parallel:
                futures = parallel.submit(n, adj, prepared, options, solver_names=pending)
                for future in as_completed(futures):
                    name = futures[future]
                    try:
                        result = future.result()
                        row = _record_result(dict(base, Solver=name), result, n, adj)
                    except Exception as exc:
                        result = None
                        row = dict(base, Solver=name, Status="SOLVER_ERROR",
                                   Error=f"{type(exc).__name__}: {exc}",
                                   Runtime=round(time.perf_counter() - started, 4))
                    save(row, result)
            else:
                solve_started = time.perf_counter()
                try:
                    if num_edges == 0:
                        result = {"status": "OPTIMAL", "objective": 0, "labels": prepared.initial,
                                  "best_bound": 0, "gap": 0., "build_time": 0., "solve_time": 0., "nodes": 0}
                    else:
                        if solve is None:
                            solve = load_solver(solver_name)
                        kwargs = {"time_limit": time_limit}
                        if solver_name != "cp":
                            kwargs.update(options, prepared=prepared)
                        result = solve(n, adj, **kwargs)
                        if solver_name == "cp" and result["status"] == "TIME_LIMIT" and result["labels"] is None:
                            result.update(labels=prepared.initial, objective=prepared.upper_bound,
                                          used_heuristic_fallback=True)
                    result["runtime"] = time.perf_counter() - solve_started
                    row = _record_result(dict(base, Solver=solver_name), result, n, adj)
                except Exception as exc:
                    result = None
                    row = dict(base, Solver=solver_name, Status="SOLVER_ERROR",
                               Error=f"{type(exc).__name__}: {exc}",
                               Runtime=round(time.perf_counter() - solve_started, 4))
                save(row, result)
    return results


def main():
    parser = argparse.ArgumentParser(description="Run BMP CP, ILP or parallel ILP experiments")
    parser.add_argument("--solver", choices=(*SOLVERS, "parallel"), default="parallel")
    parser.add_argument("--time-limit", type=float, default=3600,
                        help="seconds for model building and optimization per solver (default: 3600)")
    parser.add_argument("--threads", type=int, choices=range(1, MAX_THREADS + 1), default=1,
                        help="threads per solver, hard maximum 3")
    parser.add_argument("--focus", choices=FOCUSES, default="balanced")
    parser.add_argument("--formulation", choices=FORMULATIONS, default="assignment")
    parser.add_argument("--heuristic-seconds", type=float, default=.25,
                        help="shared local-search budget per instance, excluding BFS/bounds")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--instances", nargs="+")
    parser.add_argument("--output")
    parser.add_argument("--restart", action="store_true",
                        help="discard the selected output files and rerun; default resumes saved results")
    parser.add_argument("--start-index", type=int, default=0,
                        help="skip this many entries (default: 0)")
    parser.add_argument("--max-vertices", type=int, default=400,
                        help="inclusive vertex limit (default: 400, n <= 400); 0 disables the limit")
    parser.add_argument("--log", action="store_true")
    args = parser.parse_args()
    try:
        results = run_all(args.solver, args.time_limit, args.instances, args.output,
                          args.max_vertices or None, threads=args.threads, focus=args.focus,
                          formulation=args.formulation, seed=args.seed,
                          heuristic_seconds=args.heuristic_seconds,
                          start_index=args.start_index, log=args.log, resume=not args.restart)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return int(any(row["Status"] in {"INPUT_ERROR", "SOLVER_ERROR", "INVALID_SOLUTION"}
                   for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
