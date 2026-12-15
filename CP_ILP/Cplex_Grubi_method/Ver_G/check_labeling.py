from numbers import Integral

if __package__:
    from .bmp_graph import graph_edges
else:
    from bmp_graph import graph_edges


def check_bmp_labeling(n, adj, labels, objective=None):
    edges = graph_edges(n, adj)
    if labels is None:
        return False, None

    vertices = set(range(1, n + 1))
    if set(labels) != vertices:
        return False, None

    values = list(labels.values())
    if any(
        isinstance(x, bool) or not isinstance(x, Integral) or x < 1 or x > n
        for x in values
    ):
        return False, None

    if len(set(values)) != n:
        return False, None

    bandwidth = max(
        (abs(labels[u] - labels[v]) for u, v in edges),
        default=0,
    )

    if objective is not None and objective + 1e-6 < bandwidth:
        return False, None

    return True, bandwidth
