"""Regression tests for the four paper variants. Run under Linux / WSL."""
import importlib.util
import itertools
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("SAT_Loop", "Incremental_SAT", "Incremental_SAT_SB", "Basic_SAT")


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load(ROOT / "sat_runner.py")


def variant(name):
    folder = ROOT / name
    return dict(encoding=load(folder / "Constraint_model.py"),
                bounds=load(folder / "cal_bound.py"),
                check=load(folder / "check_model.py").check,
                solve=load(folder / "run_solver.py").solve_with_timeout,
                incremental=name != "SAT_Loop")


def graph(n, edges):
    adj = [[] for _ in range(n + 1)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    return adj


class PaperSATTests(unittest.TestCase):
    def test_reader_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "example.mtx"
            file.write_text("%%MatrixMarket matrix coordinate real general\n"
                            "5 5 5\n3 2 1\n2 3 1\n5 1 0\n1 1 1\n4 2 1\n")
            for name in VARIANTS:
                reader = load(ROOT / name / "read_file.py")
                self.assertEqual(reader.read_mtx_to_adj(file), (5, 2, graph(5, [(2, 3), (2, 4)])))
                cases = load(ROOT / name / "list_instance.py").list_data
                self.assertEqual(len(cases), 54)
                self.assertEqual(len({f.replace("_", "") for f in cases}), 54)
                self.assertIn("bcsstk04.mtx", cases)

    def test_all_simple_graphs_through_four_vertices(self):
        for name in VARIANTS:
            cfg = variant(name)
            enc = cfg["encoding"]
            for n in range(2, 5):
                possible = list(itertools.combinations(range(1, n + 1), 2))
                for mask in range(1 << len(possible)):
                    edges = [e for i, e in enumerate(possible) if mask & (1 << i)]
                    adj = graph(n, edges)
                    optimum = min(max((abs(p[u-1] - p[v-1]) for u, v in edges), default=0)
                                  for p in itertools.permutations(range(n)))
                    if cfg["incremental"]:
                        clauses, _, solver = enc.label_condition(n, adj, n - 1)
                    for b in range(n - 1, -1, -1):
                        with self.subTest(variant=name, n=n, edges=edges, bound=b):
                            if cfg["incremental"]:
                                clauses = enc.add_constraint(n, b, adj, clauses, solver)
                            else:
                                _, _, solver = enc.label_condition(n, adj, b)
                            sat, model = solver.solve()
                            self.assertEqual(sat, b >= optimum)
                            if sat:
                                labels, valid = cfg["check"](n, len(edges), adj, b, model)
                                self.assertTrue(valid)
                                self.assertEqual(sorted(labels[1:]), list(range(1, n+1)))
                                self.assertTrue(all(abs(labels[u]-labels[v]) <= b for u,v in edges))
                                if name == "Incremental_SAT_SB":
                                    self.assertLessEqual(labels[1], (n + 1) // 2)

    def test_timeout_keeps_actual_bandwidth(self):
        # A cycle has bandwidth 2 and degree bound 1. Stop while trying b=1.
        adj = graph(4, [(1, 2), (2, 3), (3, 4), (4, 1)])
        for name in VARIANTS:
            cfg = variant(name)
            def force_timeout(solver, remaining):
                sat, model = solver.solve()
                return ("On_Time", sat, model) if sat else ("Time_Out", None, None)
            cfg["solve"] = force_timeout
            row = runner.optimize(4, 4, adj, 10, **cfg)
            self.assertEqual((row["Status"], row["Result"]), ("TIME_OUT", 2))
            self.assertEqual(cfg["bounds"].bandwidth(adj, [0] + row["Labels"]), 2)

    def test_initial_incumbent_and_error_paths(self):
        adj = graph(4, [(1, 2), (1, 3), (1, 4)])
        for name in VARIANTS:
            cfg = variant(name)
            self.assertEqual(cfg["bounds"].find_lowerbound(4, adj), 2)
            for reply, status in [(("Time_Out", None, None), "TIME_OUT"),
                                  (("Memory_Out", None, "oom"), "MEMORY_OUT"),
                                  (("Error", None, "failure"), "SOLVER_ERROR"),
                                  (("On_Time", False, None), "SOLVER_ERROR"),
                                  (("On_Time", True, (None,)), "INVALID_SOLUTION")]:
                cfg["solve"] = lambda solver, remaining: reply
                row = runner.optimize(4, 3, adj, 10, **cfg)
                self.assertEqual((row["Status"], row["Result"]), (status, 2))

    def test_budget_includes_formula_construction(self):
        cfg = variant("SAT_Loop")
        cfg["encoding"] = SimpleNamespace(label_condition=lambda *args: time.sleep(1))
        row = runner.optimize(3, 2, graph(3, [(1, 2), (2, 3)]), 0.03, **cfg)
        self.assertEqual((row["Status"], row["Result"]), ("TIME_OUT", 1))

    def test_forked_solver(self):
        for name in VARIANTS:
            row = runner.optimize(4, 3, graph(4, [(1, 2), (2, 3), (3, 4)]), 10, **variant(name))
            self.assertEqual((row["Status"], row["Result"]), ("OPTIMIZE", 1))


if __name__ == "__main__":
    unittest.main()
