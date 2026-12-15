if __package__:
    from .cplex_model import solve_bmp_cplex as _solve
else:
    from cplex_model import solve_bmp_cplex as _solve


def solve_bmp_cplex(n, adj, time_limit=3600, **kwargs):
    kwargs["formulation"] = "assignment"
    return _solve(n, adj, time_limit=time_limit, **kwargs)
