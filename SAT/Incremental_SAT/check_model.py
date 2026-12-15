def getVal(i, j, n):
    return (i - 1) * n + j


def check(n, m, adj, val, model):
    """Decode the true prefix of each L row in a 1-indexed Boolean model."""
    pos = [0] * (n + 1)
    if model is None or len(model) <= n * n:
        return pos, False
    for u in range(1, n + 1):
        for j in range(1, n + 1):
            bit = model[getVal(u, j, n)]
            if bit is True and pos[u] == j - 1:
                pos[u] = j
            elif bit is not False:
                return pos, False
    if set(pos[1:]) != set(range(1, n + 1)):
        return pos, False
    return pos, all(abs(pos[u] - pos[v]) <= val
                    for u in range(1, n + 1) for v in adj[u])
