from numbers import Integral


def graph_edges(n, adj):
    """Validate 1-based adjacency and normalize undirected edges."""
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("n must be a positive integer")
    edges = set()
    for u in range(1, n + 1):
        try:
            neighbors = adj[u]
        except (IndexError, KeyError, TypeError) as exc:
            raise ValueError(f"Missing adjacency for vertex {u}") from exc
        for v in neighbors:
            if isinstance(v, bool) or not isinstance(v, Integral) or not 1 <= v <= n:
                raise ValueError(f"Invalid neighbor {v} of vertex {u}")
            if u != v:
                edges.add((min(u, v), max(u, v)))
    return edges


def bandwidth(labels, edges):
    return max((abs(labels[u] - labels[v]) for u, v in edges), default=0)
