from pycryptosat import Solver
from pysat.card import CardEnc, EncType
from pysat.formula import IDPool


def label_condition(n, adj, val, symmetry_breaking=True):
    def E(u, label):
        return (u - 1) * n + label

    solver = Solver(threads=1)
    num_var = n * n
    num_clause = 0
    vpool = IDPool(start_from=num_var + 1)

    def add(clause):
        nonlocal num_clause
        solver.add_clause(clause)
        num_clause += 1

    for u in range(1, n + 1):
        enc = CardEnc.equals(
            lits=[E(u, label) for label in range(1, n + 1)],
            bound=1,
            vpool=vpool,
            encoding=EncType.totalizer,
        )
        for clause in enc.clauses:
            add(clause)

    for label in range(1, n + 1):
        enc = CardEnc.equals(
            lits=[E(u, label) for u in range(1, n + 1)],
            bound=1,
            vpool=vpool,
            encoding=EncType.totalizer,
        )
        for clause in enc.clauses:
            add(clause)

    if symmetry_breaking and n >= 2:
        vertices = sorted(
            range(1, n + 1),
            key=lambda u: (-len(set(adj[u]) - {u}), u),
        )
        first, second = sorted(vertices[:2])
        for first_label in range(1, n + 1):
            for second_label in range(1, first_label + 1):
                add([-E(first, first_label), -E(second, second_label)])

    num_var = max(num_var, vpool.top)
    return num_clause, num_var, solver


def add_constraint(n, val, adj, num_clause, solver):
    def E(u, label):
        return (u - 1) * n + label

    if val < 0:
        solver.add_clause([])
        return num_clause + 1

    for u in range(1, n + 1):
        for v in sorted(set(adj[u])):
            if u >= v:
                continue
            for first_label in range(1, n + 1):
                for second_label in range(1, first_label - val):
                    solver.add_clause([-E(u, first_label), -E(v, second_label)])
                    num_clause += 1
                for second_label in range(first_label + val + 1, n + 1):
                    solver.add_clause([-E(u, first_label), -E(v, second_label)])
                    num_clause += 1

    return num_clause
