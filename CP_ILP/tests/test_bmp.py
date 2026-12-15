import contextlib
import csv
import importlib.util
import io
import itertools
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from Cplex_Grubi_method.Ver_G import cal_bound, read_file, run_MIP
from Cplex_Grubi_method.Ver_G.check_labeling import check_bmp_labeling


def adjacency(n, edges):
    adj = [[] for _ in range(n + 1)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    return adj


def exact_bandwidth(n, edges):
    return min(max((abs(p[u - 1] - p[v - 1]) for u, v in edges), default=0)
               for p in itertools.permutations(range(1, n + 1)))


class BMPTests(unittest.TestCase):
    def test_matrix_market_undirected_and_isolated(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "graph.mtx"
            path.write_text("%%MatrixMarket matrix coordinate real general\n"
                            "% example\n\n4 4 5\n1 2 1\n2 1 2\n"
                            "2 3 1\n3 3 1\n1 4 0\n", encoding="utf-8")
            n, count, adj = read_file.read_mtx_to_adj(path)
        self.assertEqual((n, count), (4, 2))
        self.assertEqual(adj, [[], [2], [1, 3], [2], []])

    def test_invalid_matrix_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.mtx"
            for body in ("3 3 1\n1 4\n", "3 3 2\n1 2\n", "2 3 0\n"):
                path.write_text("%%MatrixMarket matrix coordinate pattern symmetric\n"
                                + body, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_file.read_mtx_to_adj(path)

    def test_checker_and_bounds(self):
        edges = [(1, 2), (1, 3), (1, 4), (1, 5)]
        adj = adjacency(5, edges)
        labels = {1: 3, 2: 1, 3: 2, 4: 4, 5: 5}
        self.assertEqual(check_bmp_labeling(5, adj, labels, 2), (True, 2))
        self.assertEqual(check_bmp_labeling(5, adj, labels, 1), (False, None))
        self.assertEqual(check_bmp_labeling(5, adj, dict.fromkeys(labels, 1)),
                         (False, None))
        self.assertEqual(check_bmp_labeling(5, adj, None), (False, None))
        self.assertEqual(cal_bound.find_lowerbound(5, adj), 2)
        self.assertGreaterEqual(cal_bound.find_upperbound(5, adj), 2)

    def test_batch_runs_each_instance_for_each_solver(self):
        # Regression: solve was previously outside the loop and inside 'else'.
        for solver_name in run_MIP.SOLVERS:
            with self.subTest(solver=solver_name), tempfile.TemporaryDirectory() as folder:
                output = Path(folder) / "results.csv"
                graph = (3, 2, adjacency(3, [(1, 2), (2, 3)]))
                solution = {"status": "OPTIMAL", "objective": 1,
                            "labels": {1: 1, 2: 2, 3: 3}}
                with patch.object(read_file, "read_mtx_to_adj", return_value=graph), \
                        patch.object(run_MIP, "load_solver") as load:
                    load.return_value.return_value = solution
                    captured = io.StringIO()
                    with contextlib.redirect_stdout(captured):
                        rows = run_MIP.run_all(solver_name, filenames=["a", "b"],
                                               output_path=output, start_index=0)
                    self.assertEqual(load.return_value.call_count, 2)
                    self.assertEqual([row["Result"] for row in rows], [1, 1])
                    messages = captured.getvalue().splitlines()
                    self.assertEqual(len(messages), 4)
                    self.assertTrue(messages[0].startswith("[RUN] a | n=3"))
                    self.assertTrue(messages[1].startswith("[DONE] a |"))
                    self.assertTrue(messages[2].startswith("[RUN] b | n=3"))
                    self.assertTrue(messages[3].startswith("[DONE] b |"))
                    with output.open(encoding="utf-8") as stream:
                        self.assertEqual(len(list(csv.DictReader(stream))), 2)

    def test_batch_records_failure_and_continues(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(read_file, "read_mtx_to_adj", side_effect=[
                OSError("missing input"), (2, 0, [[], [], []])
            ]):
                with contextlib.redirect_stdout(io.StringIO()):
                    rows = run_MIP.run_all("gurobi", filenames=["missing", "empty"],
                                          output_path=Path(folder) / "result.csv", start_index=0)
            self.assertEqual(rows[0]["Status"], "INPUT_ERROR")
            self.assertIn("missing input", rows[0]["Error"])
            self.assertEqual(rows[1]["Result"], 0)

    def test_explicit_limit_excludes_400_vertices(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(read_file, "read_mtx_to_adj", side_effect=[
                (399, 1, adjacency(399, [(1, 2)])),
                (400, 1, adjacency(400, [(1, 2)])),
            ]), patch.object(run_MIP, "load_solver") as load:
                load.return_value.return_value = {
                    "status": "OPTIMAL", "objective": 1,
                    "labels": {u: u for u in range(1, 400)},
                }
                captured = io.StringIO()
                with contextlib.redirect_stdout(captured):
                    rows = run_MIP.run_all("gurobi", filenames=["n399", "n400"], max_vertices=399,
                                          output_path=Path(folder) / "result.csv", start_index=0)
                load.return_value.assert_called_once()
            self.assertEqual(rows[0]["Result"], 1)
            self.assertEqual(rows[1]["Status"], "SKIPPED_SIZE")
            self.assertIn("[RUN] n399 | n=399", captured.getvalue())
            self.assertIn("[SKIP] n400 | n=400 > 399", captured.getvalue())
            self.assertNotIn("[RUN] n400", captured.getvalue())

    def test_solvers_match_exhaustive_enumeration(self):
        cases = [
            (1, []), (4, []),
            (4, [(1, 2), (2, 3), (3, 4)]),
            (4, [(1, 2), (2, 3), (3, 4), (4, 1)]),
            (4, list(itertools.combinations(range(1, 5), 2))),
            (5, [(1, 2), (1, 3), (1, 4), (1, 5)]),
            (5, [(1, 2), (3, 4)]),
        ]
        solvers = []
        if importlib.util.find_spec("gurobipy"):
            solvers.append(run_MIP.load_solver("gurobi"))
        if importlib.util.find_spec("docplex") and importlib.util.find_spec("cplex"):
            solvers.extend([run_MIP.load_solver("cplex"),
                            run_MIP.load_solver("cplex_binary")])
        if importlib.util.find_spec("docplex") and shutil.which("cpoptimizer"):
            solvers.append(run_MIP.load_solver("cp"))
        if not solvers:
            self.skipTest("No solver runtime installed")
        for solve in solvers:
            for n, edges in cases:
                with self.subTest(solver=solve.__module__, n=n, edges=edges):
                    captured = io.StringIO()
                    with contextlib.redirect_stdout(captured):
                        result = solve(n, adjacency(n, edges), time_limit=5)
                    self.assertEqual(captured.getvalue(), "")
                    self.assertEqual(result["objective"], exact_bandwidth(n, edges))
                    self.assertTrue(check_bmp_labeling(
                        n, adjacency(n, edges), result["labels"], result["objective"]
                    )[0])


if __name__ == "__main__":
    unittest.main()
