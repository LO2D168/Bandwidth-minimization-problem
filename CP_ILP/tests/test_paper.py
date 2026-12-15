import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from Cplex_Grubi_method.Ver_G import cal_bound, list_instance, mip_common, run_MIP


class PaperTests(unittest.TestCase):
    def test_instance_set(self):
        self.assertEqual(len(list_instance.list_data), 54)
        self.assertEqual(len({f.replace("_", "") for f in list_instance.list_data}), 54)
        self.assertIn("bcsstk04.mtx", list_instance.list_data)

    def test_prepared_graph_cannot_certify_another_graph(self):
        triangle = [[], [2, 3], [1, 3], [1, 2]]
        prepared = cal_bound.prepare_graph(3, triangle)
        with self.assertRaisesRegex(ValueError, "Prepared graph"):
            mip_common.solve_components(3, [[], [3], [], [1]], None, prepared=prepared)

    def test_cp_metadata_and_default_inclusive_size_limit(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            graph = (400, 0, [[] for _ in range(401)])
            with patch.object(run_MIP.read_file, "read_mtx_to_adj", return_value=graph):
                rows = run_MIP.run_all("cp", filenames=["a"], threads=3,
                                       output_path=Path(folder) / "cp.csv")
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0]["Result"], rows[0]["Threads"], rows[0]["Formulation"]),
                             (0, 1, "cp"))

    def test_resume_requires_matching_configuration(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            output = Path(folder) / "test.csv"
            graph = (2, 1, [[], [2], [1]])
            def fake(*args, **kwargs):
                return dict(status="TIME_LIMIT", objective=1, labels={1: 1, 2: 2})
            with patch.object(run_MIP.read_file, "read_mtx_to_adj", return_value=graph), \
                    patch.object(run_MIP, "load_solver", return_value=fake):
                for changes in ({}, {"threads": 2}, {"formulation": "order"},
                                {"time_limit": 60}, {"seed": 1}, {"heuristic_seconds": 0}):
                    args = dict(filenames=["x"], output_path=output, **changes)
                    self.assertEqual(len(run_MIP.run_all("cplex", **args)), 1)
                    self.assertEqual(run_MIP.run_all("cplex", **args), [])
