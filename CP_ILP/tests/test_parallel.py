from concurrent.futures import Future
import contextlib
import csv
import io
import itertools
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from Cplex_Grubi_method.Ver_G import cal_bound, mip_common, run_MIP
from Cplex_Grubi_method.Ver_G.check_labeling import check_bmp_labeling
from test_bmp import adjacency, exact_bandwidth


class ParallelTests(unittest.TestCase):
    def test_native_backends_optimize_both_formulations(self):
        import importlib.util

        backends = []
        if importlib.util.find_spec("cplex"):
            from Cplex_Grubi_method.Ver_G.cplex_model import _solve_component
            backends.append(("cplex", _solve_component, None))
        with contextlib.ExitStack() as stack:
            if importlib.util.find_spec("gurobipy"):
                import gurobipy as gp
                from Cplex_Grubi_method.Ver_G.gurobi_model import _solve_component
                env = stack.enter_context(gp.Env(empty=True))
                env.setParam("OutputFlag", 0)
                env.setParam("ThreadLimit", 3)
                env.start()
                backends.append(("gurobi", _solve_component, env))
            if not backends:
                self.skipTest("No native solver installed")
            rng = random.Random(12)
            for _ in range(5):
                n = 6
                edges = tuple(edge for edge in itertools.combinations(range(1, n + 1), 2)
                              if rng.random() < .45)
                optimum = exact_bandwidth(n, edges)
                # Force actual optimization, including cases preprocessing
                # could otherwise certify without building a solver model.
                component = cal_bound.Component(tuple(range(1, n + 1)), edges,
                                                 {u: u for u in range(1, n + 1)}, 0, n - 1)
                for name, backend, env in backends:
                    for formulation in mip_common.FORMULATIONS:
                        with self.subTest(solver=name, formulation=formulation, edges=edges):
                            result = backend(component, time_limit=5, threads=3, focus="balanced",
                                             formulation=formulation, seed=0, log=False, environment=env)
                            self.assertEqual(result["status"], "OPTIMAL")
                            self.assertEqual(result["best_bound"], optimum)
                            self.assertTrue(check_bmp_labeling(n, adjacency(n, edges),
                                                               result["labels"], optimum)[0])

    def test_bounds_and_heuristics_against_exhaustive_search(self):
        pairs = list(itertools.combinations(range(1, 5), 2))
        cases = [(4, [edge for i, edge in enumerate(pairs) if mask & (1 << i)])
                 for mask in range(1 << len(pairs))]
        rng = random.Random(84)
        cases += [(6, [edge for edge in itertools.combinations(range(1, 7), 2)
                       if rng.random() < .4]) for _ in range(15)]
        for n, edges in cases:
            adj = adjacency(n, edges)
            prepared = cal_bound.prepare_graph(n, adj, heuristic_seconds=.002)
            optimum = exact_bandwidth(n, edges)
            self.assertLessEqual(prepared.lower_bound, optimum)
            self.assertGreaterEqual(prepared.upper_bound, optimum)
            self.assertTrue(check_bmp_labeling(n, adj, prepared.initial, prepared.upper_bound)[0])

    def test_formulations_admit_every_permutation_and_its_reversal(self):
        edges = ((1, 2), (2, 3), (3, 4), (4, 5), (1, 5))
        component = cal_bound.Component(tuple(range(1, 6)), edges,
                                         {u: u for u in range(1, 6)}, 0, 4)
        for formulation in mip_common.FORMULATIONS:
            for permutation in itertools.permutations(range(1, 6)):
                component.initial = dict(enumerate(permutation, 1))
                _, _, _, values = mip_common.variable_data(component, formulation)
                values[5] = max(abs(permutation[u - 1] - permutation[v - 1]) for u, v in edges)
                for columns, coefficients, sense, rhs in mip_common.constraint_rows(component, formulation):
                    lhs = sum(values[j] * a for j, a in zip(columns, coefficients))
                    self.assertTrue(lhs <= rhs + 1e-9 if sense == "L" else abs(lhs - rhs) < 1e-9)

    def test_tightened_edge_big_m_preserves_all_feasible_orders(self):
        edges = ((1, 2), (2, 3), (3, 4), (4, 5), (1, 5))
        component = cal_bound.Component(tuple(range(1, 6)), edges,
                                         {u: u for u in range(1, 6)}, 2, 2)
        for p in itertools.permutations(range(1, 6)):
            if max(abs(p[u - 1] - p[v - 1]) for u, v in edges) > 2:
                continue
            component.initial = dict(enumerate(p, 1))
            _, _, _, values = mip_common.variable_data(component, "order")
            for columns, coefficients, sense, rhs in mip_common.constraint_rows(component, "order"):
                self.assertLessEqual(sum(values[j] * a for j, a in zip(columns, coefficients)), rhs + 1e-9)

    def test_hard_thread_limit_at_cli_and_api(self):
        for threads in (0, 4, True, 3.5):
            with self.assertRaises(ValueError):
                mip_common.validate_options(5, threads, "balanced", "order")
        with patch("sys.argv", ["main.py", "--threads", "4"]), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                run_MIP.main()
        self.assertEqual(exc.exception.code, 2)

    def test_results_saved_for_both_solvers_and_failure_isolated(self):
        class FakeParallel:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def submit(self, n, adj, prepared, options, *, solver_names=None):
                self_options.append(options.copy())
                first, second = Future(), Future()
                first.set_result({"status": "OPTIMAL", "objective": 1,
                                  "labels": {1: 1, 2: 2, 3: 3},
                                  "best_bound": 1, "gap": 0., "runtime": .1})
                second.set_result({"status": "SOLVER_ERROR", "objective": None,
                                   "labels": None, "error": "license failed", "runtime": .2})
                return {first: "gurobi", second: "cplex"}

        self_options = []
        graph = (3, 2, adjacency(3, [(1, 2), (2, 3)]))
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "results.csv"
            with patch.object(run_MIP, "ParallelSolvers", FakeParallel), \
                    patch.object(run_MIP.read_file, "read_mtx_to_adj", return_value=graph), \
                    contextlib.redirect_stdout(io.StringIO()):
                rows = run_MIP.run_all("parallel", filenames=["a", "b"],
                                       output_path=output, time_limit=7, start_index=0)
            self.assertEqual(len(rows), 4)
            for name in ("gurobi", "cplex"):
                with (Path(folder) / f"results_{name}.csv").open(encoding="utf-8") as stream:
                    saved = list(csv.DictReader(stream))
                self.assertEqual(len(saved), 2)
                self.assertTrue(all(row["Solver"] == name for row in saved))
                self.assertTrue(all(row["Status"] == ("OPTIMAL" if name == "gurobi" else "SOLVER_ERROR")
                                    for row in saved))
            entries = [json.loads(line) for line in output.with_suffix(".solutions.jsonl").read_text().splitlines()]
            self.assertEqual(len(entries), 4)
        self.assertEqual([options["time_limit"] for options in self_options], [7, 7])
        self.assertEqual([options["threads"] for options in self_options], [1, 1])

    def test_component_assembly_uses_maximum_and_shared_time_budget(self):
        edges = [(1, 2), (2, 3), (3, 4), (4, 1),
                 (5, 6), (6, 7), (7, 8), (8, 5)]
        adj = adjacency(8, edges)
        prepared = cal_bound.prepare_graph(8, adj, heuristic_seconds=0)
        prepared.lower_bound = 0
        for component in prepared.components:
            component.lower_bound = 0
            component.upper_bound = 3
            component.initial = {u: u for u in range(1, 5)}
        budgets = []

        def backend(component, **kwargs):
            budgets.append(kwargs["time_limit"])
            return {"status": "OPTIMAL", "labels": {1: 1, 2: 2, 3: 4, 4: 3},
                    "best_bound": 2, "build_time": .1, "solve_time": 1., "nodes": 10}

        result = mip_common.solve_components(8, adj, backend, time_limit=6, prepared=prepared)
        self.assertEqual(budgets, [3., 4.9])
        self.assertEqual(result["objective"], 2)
        self.assertEqual(result["best_bound"], 2)
        self.assertEqual(result["status"], "OPTIMAL")
        self.assertEqual(result["nodes"], 20)
        self.assertTrue(check_bmp_labeling(8, adj, result["labels"], 2)[0])
