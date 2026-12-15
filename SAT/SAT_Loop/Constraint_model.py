from pycryptosat import Solver
from pysat.card import CardEnc, EncType
from pysat.formula import IDPool


def label_condition(n, adj, val, vpool=None):
    def zeroCell():
        return n * n * 2 + 1

    def L(i, j):
        if i > n or j > n:
            return zeroCell()
        return (i - 1) * n + j
    def X(i, j):
        if i > n or j > n:
            return zeroCell()
        return n * n + (i - 1) * n + j

    solver = Solver(threads=1)
    num_var = n * n * 2 + 1
    # Reserve both order layers and the false sentinel before any totalizer.
    if vpool is None:
        vpool = IDPool(start_from=num_var + 1)
    elif vpool.top < num_var:
        raise ValueError("IDPool must reserve L, X and the sentinel")
    num_clause = 0

    solver.add_clause([-zeroCell()])
    num_clause += 1

    for i in range(1, n + 1):
        solver.add_clause([L(i, 1)])
        solver.add_clause([X(1, i)])
        num_clause += 2

    for i in range(1, n):
        for j in range(1, n + 1):
            solver.add_clause([-X(i + 1, j), X(i, j)])
            num_clause += 1

    for i in range(1, n + 1):
        for j in range(1, n):
            solver.add_clause([-L(i, j + 1), L(i, j)])
            num_clause += 1

    for u in range(1, n + 1):
        for v in range(2, n + 1, 2):
            solver.add_clause([-L(u, v),
                               L(u, v + 1),
                               X(u, v),
                               ])

            solver.add_clause([
                -L(u, v),
                L(u, v + 1),
                -X(u + 1, v),
            ])

            solver.add_clause([
                -X(u, v),
                X(u + 1, v),
                L(u, v),
            ])

            solver.add_clause([
                -X(u, v),
                X(u + 1, v),
                -L(u, v + 1),
            ])
            num_clause += 4

    for u in range(1, n + 1):
        for v in adj[u]:
            for _val in range(1, n + 1):
                if _val - val - 1 > 0:
                    solver.add_clause([-L(u, _val), L(v, _val - val)])
                    num_clause += 1

    for i in range(1, n + 1, 2):
        lits = [L(j, i) for j in range(1, n + 1)]
        enc = CardEnc.equals(lits=lits, bound=n - i + 1, vpool=vpool, encoding=EncType.totalizer)

        for cls in enc.clauses:
            solver.add_clause(cls)

        num_clause += len(enc.clauses)

    num_var = max(num_var, vpool.top)

    return num_clause, num_var, solver
