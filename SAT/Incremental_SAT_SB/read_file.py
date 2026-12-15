from pathlib import Path


def read_mtx_to_adj(filename):
    """Read a square coordinate Matrix Market matrix as a simple undirected graph.

    Preserve isolated vertices, ignore diagonal/zero entries, and collapse
    duplicate edges regardless of the matrix's symmetry declaration.
    """
    mtx_path = Path(filename)
    if not mtx_path.is_absolute():
        mtx_path = Path(__file__).resolve().parents[2] / "testcase" / mtx_path
    with mtx_path.open(encoding="utf-8-sig") as stream:
        header = stream.readline().strip().lower().split()
        if (len(header) != 5 or header[:3] != ["%%matrixmarket", "matrix", "coordinate"]
                or header[3] not in {"pattern", "real", "integer", "complex"}
                or header[4] not in {"general", "symmetric", "skew-symmetric", "hermitian"}):
            raise ValueError(f"Unsupported Matrix Market header in {mtx_path}")
        lines = (line.strip() for line in stream)
        lines = (line for line in lines if line and not line.startswith("%"))
        try:
            n, cols, count = map(int, next(lines).split())
        except (StopIteration, ValueError) as exc:
            raise ValueError(f"Invalid matrix dimensions in {mtx_path}") from exc
        if n < 1 or n != cols or count < 0:
            raise ValueError("BMP requires a nonempty square matrix")
        edges = set()
        entries = 0
        for line in lines:
            fields = line.split()
            expected = {"pattern": 2, "complex": 4}.get(header[3], 3)
            if len(fields) != expected:
                raise ValueError(f"Invalid matrix entry: {line}")
            u, v = map(int, fields[:2])
            if not (1 <= u <= n and 1 <= v <= n):
                raise ValueError(f"Vertex index out of range: {u}, {v}")
            entries += 1
            nonzero = header[3] == "pattern" or any(float(x) != 0 for x in fields[2:])
            if u != v and nonzero:
                edges.add((min(u, v), max(u, v)))
        if entries != count:
            raise ValueError(f"Expected {count} matrix entries, found {entries}")
    adj = [[] for _ in range(n + 1)]
    for u, v in sorted(edges):
        adj[u].append(v)
        adj[v].append(u)
    return n, len(edges), adj
