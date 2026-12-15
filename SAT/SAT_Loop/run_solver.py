import multiprocessing as mp
import traceback


def _solve_worker(solver, assumptions, conn):
    try:
        sat, model = solver.solve(assumptions=assumptions or [])
        conn.send(("On_Time", sat, model))
    except MemoryError:
        conn.send(("Memory_Out", None, "Solver ran out of memory"))
    except Exception:
        conn.send(("Error", None, traceback.format_exc()))
    finally:
        conn.close()


def solve_with_timeout(solver, timeout: float, assumptions=None):
    if timeout is None or timeout <= 0:
        return "Time_Out", None, None

    ctx = mp.get_context("fork")
    parent, child = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_solve_worker, args=(solver, assumptions, child))
    try:
        process.start()
        child.close()
        if not parent.poll(timeout):
            return "Time_Out", None, None
        try:
            return parent.recv()
        except (EOFError, OSError):
            process.join(timeout=0.5)
            return "Error", None, f"Solver exited without a model (exit code {process.exitcode})"
    finally:
        child.close()
        parent.close()
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
