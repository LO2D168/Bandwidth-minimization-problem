from pathlib import Path
import sys


def main(argv=None):
    if sys.platform == "win32":
        raise SystemExit("Use Linux or WSL for fork-based CryptoMiniSat experiments.")
    if __package__:
        from . import Constraint_model, cal_bound, check_model, list_instance, read_file, run_solver
        from ..sat_runner import run
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import Constraint_model, cal_bound, check_model, list_instance, read_file, run_solver
        from sat_runner import run

    return run(encoding=Constraint_model, bounds=cal_bound, check=check_model.check,
               solve=run_solver.solve_with_timeout, read=read_file.read_mtx_to_adj,
               instances=list_instance.list_data, incremental=True,
               output="incremental_sat_sb.csv", argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
