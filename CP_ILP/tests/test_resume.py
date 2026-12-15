from concurrent.futures import Future
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from Cplex_Grubi_method.Ver_G import run_MIP
from Cplex_Grubi_method.Ver_G.parallel_solvers import ParallelSolvers
from test_bmp import adjacency


GRAPH = (3, 2, adjacency(3, [(1, 2), (2, 3)]))


def solution(status="OPTIMAL", pid=11):
    return {"status": status, "objective": 1, "labels": {1: 1, 2: 2, 3: 3},
            "best_bound": 0 if status == "TIME_LIMIT" else 1,
            "gap": 1. if status == "TIME_LIMIT" else 0.,
            "runtime": .1, "worker_pid": pid}


class ResumeTests(unittest.TestCase):
    def test_timeout_continues_batch_and_is_not_replayed_on_resume(self):
        submissions = []

        class FakeParallel:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def submit(self, n, adj, prepared, options, *, solver_names=None):
                submissions.append((solver_names, options.copy()))
                futures = {}
                for name in solver_names:
                    future = Future()
                    status = "TIME_LIMIT" if len(submissions) == 1 else "OPTIMAL"
                    future.set_result(solution(status, 11 if name == "gurobi" else 22))
                    futures[future] = name
                return futures

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "results.csv"
            with patch.object(run_MIP, "ParallelSolvers", FakeParallel), \
                    patch.object(run_MIP.read_file, "read_mtx_to_adj", return_value=GRAPH), \
                    contextlib.redirect_stdout(io.StringIO()):
                first = run_MIP.run_all(filenames=["a", "b"], output_path=output,
                                        time_limit=7, start_index=0)
                original = {path.name: path.read_bytes() for path in Path(folder).iterdir()}
                resumed = run_MIP.run_all(filenames=["a", "b", "c"], output_path=output,
                                          time_limit=7, start_index=0)
                self.assertEqual(run_MIP.run_all(filenames=["a", "b", "c"], time_limit=7,
                                                 output_path=output, start_index=0), [])
            self.assertEqual(len(submissions), 3)
            self.assertEqual([options["time_limit"] for _, options in submissions], [7, 7, 7])
            self.assertEqual({row["Status"] for row in first if row["Problem"] == "a"}, {"TIME_LIMIT"})
            self.assertEqual({row["Problem"] for row in resumed}, {"c"})
            for name, data in original.items():
                self.assertTrue((Path(folder) / name).read_bytes().startswith(data))
            with output.open(newline="", encoding="utf-8") as stream:
                saved = list(csv.DictReader(stream))
            self.assertEqual(len(saved), 6)
            self.assertEqual(len({(row["Problem"], row["Solver"]) for row in saved}), 6)
            entries = [json.loads(line) for line in output.with_suffix(".solutions.jsonl").read_text().splitlines()]
            self.assertEqual(len(entries), 6)
            for name, pid in (("gurobi", 11), ("cplex", 22)):
                self.assertEqual({entry["worker_pid"] for entry in entries if entry["solver"] == name}, {pid})

    def test_partial_instance_runs_only_missing_solver(self):
        submissions = []

        class FakeParallel:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def submit(self, n, adj, prepared, options, *, solver_names=None):
                submissions.append(solver_names)
                future = Future()
                future.set_result(solution(pid=22))
                return {future: "cplex"}

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "results.csv"
            with patch.object(run_MIP.read_file, "read_mtx_to_adj", return_value=GRAPH), \
                    patch.object(run_MIP, "load_solver", return_value=lambda *args, **kwargs: solution("TIME_LIMIT")), \
                    contextlib.redirect_stdout(io.StringIO()):
                run_MIP.run_all("gurobi", filenames=["a"], output_path=output, start_index=0)
            original = output.read_bytes()
            with patch.object(run_MIP.read_file, "read_mtx_to_adj", return_value=GRAPH), \
                    patch.object(run_MIP, "ParallelSolvers", FakeParallel), \
                    contextlib.redirect_stdout(io.StringIO()):
                resumed = run_MIP.run_all(filenames=["a"], output_path=output, start_index=0)
            self.assertEqual(submissions, [("cplex",)])
            self.assertEqual([row["Solver"] for row in resumed], ["cplex"])
            self.assertTrue(output.read_bytes().startswith(original))
            for name, status in (("gurobi", "TIME_LIMIT"), ("cplex", "OPTIMAL")):
                with output.with_name(f"results_{name}.csv").open(newline="", encoding="utf-8") as stream:
                    saved = list(csv.DictReader(stream))
                self.assertEqual(len(saved), 1)
                self.assertEqual(saved[0]["Status"], status)

    def test_resume_recovers_csv_written_before_combined_flush(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "results.csv"
            with patch.object(run_MIP.read_file, "read_mtx_to_adj", return_value=GRAPH), \
                    patch.object(run_MIP, "load_solver", return_value=lambda *args, **kwargs: solution("TIME_LIMIT")), \
                    contextlib.redirect_stdout(io.StringIO()):
                run_MIP.run_all("gurobi", filenames=["a"], output_path=output, start_index=0)
            # Simulate the combined CSV losing its last write, with both solver
            # CSVs already flushed. The journal retains both solutions.
            with output.open(newline="", encoding="utf-8") as stream:
                saved = list(csv.DictReader(stream))
            for name in ("gurobi", "cplex"):
                with output.with_name(f"results_{name}.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=run_MIP.FIELDS)
                    writer.writeheader()
                    writer.writerow(dict(saved[0], Solver=name))
            with output.open("w", newline="", encoding="utf-8") as stream:
                csv.DictWriter(stream, fieldnames=run_MIP.FIELDS).writeheader()
            with patch.object(run_MIP.read_file, "read_mtx_to_adj") as read, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_MIP.run_all(filenames=["a"], output_path=output, start_index=0), [])
                read.assert_not_called()
            with output.open(newline="", encoding="utf-8") as stream:
                recovered = list(csv.DictReader(stream))
            self.assertEqual({row["Solver"] for row in recovered}, {"gurobi", "cplex"})
            self.assertTrue(all(row["Status"] == "TIME_LIMIT" for row in recovered))

    def test_invalid_existing_csv_is_preserved_before_any_output_is_opened(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "results.csv"
            with output.open("w", newline="", encoding="utf-8") as stream:
                csv.DictWriter(stream, fieldnames=run_MIP.FIELDS).writeheader()
            side = output.with_name("results_cplex.csv")
            side.write_text("old,unsupported,columns\nkeep,these,results\n", encoding="utf-8")
            original = {path: path.read_bytes() for path in Path(folder).iterdir()}
            with self.assertRaisesRegex(ValueError, "unexpected CSV columns"):
                run_MIP.run_all(filenames=["a"], output_path=output, start_index=0)
            self.assertEqual({path: path.read_bytes() for path in Path(folder).iterdir()}, original)

    def test_explicit_restart_replaces_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "results.csv"
            with patch.object(run_MIP.read_file, "read_mtx_to_adj", return_value=GRAPH), \
                    patch.object(run_MIP, "load_solver", return_value=lambda *args, **kwargs: solution("TIME_LIMIT")), \
                    contextlib.redirect_stdout(io.StringIO()):
                run_MIP.run_all("gurobi", filenames=["a"], output_path=output, start_index=0)
                run_MIP.run_all("gurobi", filenames=["b"], output_path=output, start_index=0, resume=False)
            with output.open(newline="", encoding="utf-8") as stream:
                self.assertEqual([row["Problem"] for row in csv.DictReader(stream)], ["b"])
            entries = [json.loads(line) for line in output.with_suffix(".solutions.jsonl").read_text().splitlines()]
            self.assertEqual([entry["problem"] for entry in entries], ["b"])

    def test_cli_timeout_is_success_and_resume_is_default(self):
        for flags, resume in (([], True), (["--restart"], False)):
            with patch("sys.argv", ["main.py", *flags]), \
                    patch.object(run_MIP, "run_all", return_value=[{"Status": "TIME_LIMIT"}]) as run:
                self.assertEqual(run_MIP.main(), 0)
                self.assertEqual(run.call_args.kwargs["resume"], resume)

    def test_submit_only_dispatches_requested_solver_without_resetting_pools(self):
        class FakePool:
            def __init__(self):
                self.jobs = []

            def submit(self, *args):
                self.jobs.append(args)
                future = Future()
                future.set_result(solution("TIME_LIMIT"))
                return future

        parallel = ParallelSolvers()
        pools = {name: FakePool() for name in ("gurobi", "cplex")}
        parallel._pools = pools
        options = dict(time_limit=7, threads=3, focus="balanced", formulation="assignment")
        first = parallel.submit(*GRAPH[::2], None, options, solver_names=("cplex",))
        self.assertEqual(list(first.values()), ["cplex"])
        parallel.submit(*GRAPH[::2], None, options)
        self.assertIs(parallel._pools, pools)
        self.assertEqual([len(pools[name].jobs) for name in ("gurobi", "cplex")], [1, 2])


if __name__ == "__main__":
    unittest.main()
