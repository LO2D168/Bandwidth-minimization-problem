def getVal(i, j, n):
    return (i - 1) * n + j


def check(n, m, adj, val, model):
    pos = [-1] * (n + 1)
    if model is None or len(model) <= n * n:
        return pos, False


    for u in range(1, n + 1):
        labels = [j for j in range(1, n + 1) if model[getVal(u, j, n)]]
        if len(labels) != 1:
            print("Lỗi đỉnh không có đúng một nhãn", u)
            return pos, False
        pos[u] = labels[0]

    if len(set(pos[1:])) != n:
        print("Hoán vị lỗi trùng nhãn")
        return pos, False

    for u in range(1, n + 1):
        for v in adj[u]:
            if abs(pos[u] - pos[v]) > val:
                print("Không thỏa mãn bandwidth")
                return pos, False

    return pos, True
