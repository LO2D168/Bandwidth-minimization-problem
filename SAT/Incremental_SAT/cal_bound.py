from collections import deque


def bandwidth(adj, labels):
    return max((abs(labels[u] - labels[v])
                for u in range(1, len(adj)) for v in adj[u]), default=0)


def rcm_labeling(n, adj):
    """Reverse degree-ordered BFS, breaking ties by input vertex number."""
    order = []
    seen = set()
    def degree(u):
        return len(adj[u]), u

    for root in sorted(range(1, n + 1), key=degree):
        if root in seen:
            continue
        seen.add(root)
        queue = deque([root])
        while queue:
            u = queue.popleft()
            order.append(u)
            for v in sorted(adj[u], key=degree):
                if v not in seen:
                    seen.add(v)
                    queue.append(v)
    labels = [0] * (n + 1)
    for index, u in enumerate(order):
        labels[u] = n - index
    return labels


def find_upperbound(n, adj):
    return bandwidth(adj, rcm_labeling(n, adj))


def find_lowerbound(n, adj):
    return (max(len(adj[u]) for u in range(1, n + 1)) + 1) // 2
