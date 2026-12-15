from collections import Counter, deque
from dataclasses import dataclass
import math
import random
import time

if __package__:
    from .bmp_graph import graph_edges
else:
    from bmp_graph import graph_edges


@dataclass
class Component:
    vertices: tuple
    edges: tuple
    initial: dict
    lower_bound: int
    upper_bound: int


@dataclass
class PreparedGraph:
    n: int
    edges: tuple
    components: tuple
    initial: dict
    lower_bound: int
    upper_bound: int


def _bfs_order(root, neighbors):
    seen = {root}
    queue = deque([root])
    order = []
    while queue:
        u = queue.popleft()
        order.append(u)
        for v in neighbors[u]:
            if v not in seen:
                seen.add(v)
                queue.append(v)
    return order


def _component_bound(neighbors):
    """Valid degree, distance-ball and exact-diameter lower bounds."""
    n = len(neighbors) - 1
    bound = (max(map(len, neighbors)) + 1) // 2
    diameter = 0
    for root in range(1, n + 1):
        seen = {root}
        frontier = [root]
        radius = 0
        while frontier:
            following = []
            for u in frontier:
                for v in neighbors[u]:
                    if v not in seen:
                        seen.add(v)
                        following.append(v)
            if not following:
                break
            radius += 1
            frontier = following
            # A radius-r ball fits inside at most 2*r*B+1 labels.
            bound = max(bound, math.ceil((len(seen) - 1) / (2 * radius)))
        diameter = max(diameter, radius)
    if diameter:
        bound = max(bound, math.ceil((n - 1) / diameter))
    return bound


def _improve(labels, edges, neighbors, deadline, seed):
    """Swap critical vertices; update only incident edge lengths."""
    n = len(labels)
    labels = labels.copy()
    order = [0] * (n + 1)
    for u, p in labels.items():
        order[p] = u
    incident = [set() for _ in range(n + 1)]
    lengths = []
    for i, (u, v) in enumerate(edges):
        incident[u].add(i)
        incident[v].add(i)
        lengths.append(abs(labels[u] - labels[v]))
    counts = Counter(lengths)
    score = (max(lengths, default=0), sum(d * d for d in lengths))
    rng = random.Random(seed)
    while edges and time.perf_counter() < deadline:
        critical = [i for i, d in enumerate(lengths) if d == score[0]]
        rng.shuffle(critical)
        changed = False
        for i in critical[:16]:
            for u in edges[i]:
                positions = sorted(labels[v] for v in neighbors[u])
                target = (positions[0] + positions[-1]) // 2
                candidates = {target, positions[len(positions) // 2],
                              labels[u] - 1, labels[u] + 1}
                candidates.update(target + d for d in (-2, -1, 1, 2))
                candidates.update(rng.randint(1, n) for _ in range(4))
                for p in sorted(candidates):
                    if not 1 <= p <= n or p == labels[u]:
                        continue
                    v = order[p]
                    affected = incident[u] | incident[v]
                    removed = Counter(lengths[j] for j in affected)
                    unaffected_max = score[0]
                    while unaffected_max and counts[unaffected_max] == removed[unaffected_max]:
                        unaffected_max -= 1
                    labels[u], labels[v] = labels[v], labels[u]
                    updated = {j: abs(labels[a] - labels[b])
                               for j in affected for a, b in [edges[j]]}
                    trial = (max(unaffected_max, max(updated.values(), default=0)),
                             score[1] + sum(d * d - lengths[j] ** 2
                                            for j, d in updated.items()))
                    if trial < score:
                        for j, d in updated.items():
                            counts[lengths[j]] -= 1
                            counts[d] += 1
                            lengths[j] = d
                        order[labels[u]], order[labels[v]] = u, v
                        score = trial
                        changed = True
                        break
                    labels[u], labels[v] = labels[v], labels[u]
                if changed or time.perf_counter() >= deadline:
                    break
            if changed or time.perf_counter() >= deadline:
                break
        if not changed:
            break
    return labels


def prepare_graph(n, adj, heuristic_seconds=0.25, seed=0):
    edges = tuple(sorted(graph_edges(n, adj)))
    if not math.isfinite(heuristic_seconds) or heuristic_seconds < 0:
        raise ValueError("heuristic_seconds must be finite and nonnegative")
    neighbors = [[] for _ in range(n + 1)]
    for u, v in edges:
        neighbors[u].append(v)
        neighbors[v].append(u)
    unseen = set(range(1, n + 1))
    groups = []
    while unseen:
        root = min(unseen)
        group = _bfs_order(root, neighbors)
        unseen.difference_update(group)
        groups.append(tuple(sorted(group)))
    groups.sort(key=lambda group: (-len(group), group[0]))
    components = []
    initial = {}
    offset = 0
    total_weight = sum(len(group) ** 2 for group in groups)
    for group in groups:
        size = len(group)
        local = {u: i for i, u in enumerate(group, 1)}
        local_edges = tuple((local[u], local[v]) for u in group
                            for v in neighbors[u] if u < v)
        local_adj = [[] for _ in range(size + 1)]
        for u, v in local_edges:
            local_adj[u].append(v)
            local_adj[v].append(u)
        for row in local_adj:
            row.sort(key=lambda u: (len(local_adj[u]), u))
        degree_order = sorted(range(1, size + 1), key=lambda u: (len(local_adj[u]), u))
        # Include the original degree-BFS start, multiple roots and a
        # pseudo-peripheral root. No reversal restriction is imposed.
        roots = list(dict.fromkeys(degree_order[:8] + degree_order[-4:] +
                                   degree_order[::max(1, size // 12)]))
        if size <= 64:
            roots = degree_order
        roots.append(_bfs_order(degree_order[0], local_adj)[-1])
        candidates = []
        for root in dict.fromkeys(roots):
            labels = {u: p for p, u in enumerate(_bfs_order(root, local_adj), 1)}
            distances = [abs(labels[u] - labels[v]) for u, v in local_edges]
            candidates.append(((max(distances, default=0), sum(d * d for d in distances)), labels))
        candidates.sort(key=lambda item: item[0])
        best_score, best = candidates[0]
        lower = _component_bound(local_adj)
        budget = heuristic_seconds * size ** 2 / total_weight
        deadline = time.perf_counter() + budget
        for index, (_, labels) in enumerate(candidates[:4]):
            if best_score[0] == lower or time.perf_counter() >= deadline:
                break
            labels = _improve(labels, local_edges, local_adj,
                              time.perf_counter() + (deadline - time.perf_counter()) /
                              (min(4, len(candidates)) - index), seed + index)
            distances = [abs(labels[u] - labels[v]) for u, v in local_edges]
            score = (max(distances, default=0), sum(d * d for d in distances))
            if score < best_score:
                best_score, best = score, labels
        # Spend the remaining budget escaping local minima; keep the best
        # incumbent even when the exploratory permutation is temporarily worse.
        rng = random.Random(seed)
        current = best
        while local_edges and best_score[0] > lower and time.perf_counter() < deadline:
            trial = (best if rng.random() < .5 else current).copy()
            inverse = {p: u for u, p in trial.items()}
            for _ in range(rng.randint(2, 4)):
                critical = max(local_edges, key=lambda edge: abs(trial[edge[0]] - trial[edge[1]]))
                u = rng.choice(critical)
                target = rng.randint(1, size)
                v = inverse[target]
                trial[u], trial[v] = trial[v], trial[u]
                inverse[trial[u]], inverse[trial[v]] = u, v
            current = _improve(trial, local_edges, local_adj, min(deadline, time.perf_counter() + .03),
                               rng.randrange(2_000_000_000))
            distances = [abs(current[u] - current[v]) for u, v in local_edges]
            score = (max(distances), sum(d * d for d in distances))
            if score < best_score:
                best_score, best = score, current
        components.append(Component(group, local_edges, best, lower, best_score[0]))
        initial.update({u: offset + best[local[u]] for u in group})
        offset += size
    return PreparedGraph(n, edges, tuple(components), initial,
                         max(c.lower_bound for c in components),
                         max(c.upper_bound for c in components))


def find_labeling(n, adj):
    """A feasible permutation from multiple degree-BFS starts and local swaps."""
    return prepare_graph(n, adj).initial


def find_upperbound(n, adj):
    return prepare_graph(n, adj).upper_bound


def find_lowerbound(n, adj):
    return prepare_graph(n, adj, heuristic_seconds=0).lower_bound
