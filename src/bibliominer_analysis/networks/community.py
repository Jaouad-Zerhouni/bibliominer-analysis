"""Community detection beside Louvain: Leiden, Walktrap and Infomap.

Each algorithm is written here so that the R package can repeat it step for step
and find the same groups: the graph is read in its fixed insertion order (`_stable.ordered_graph`),
the random choices use Python's Mersenne Twister (repeated in R by `py_random`), and every
comparison of two gains is made on values rounded to 10 significant digits, so that a sum taken
in another order cannot flip a tie.

- **Leiden** (Traag, Waltman and van Eck, 2019): Louvain's local moves, from a queue, then a
  refinement that only merges nodes well connected to their community, before each aggregation;
  no community comes out internally disconnected. The refinement takes the best merge (the limit
  of its randomness parameter at zero), modularity with a resolution.
- **Walktrap** (Pons and Latapy, 2006): random walks of 4 steps; the two adjacent groups whose
  walks look most alike merge first, and the cut kept is the one of highest modularity.
- **Infomap** (Rosvall and Bergstrom, 2008): the two-level map equation, the length of the
  description of a random walk, minimised by Louvain-like moves of nodes then of modules.
"""

from __future__ import annotations

import math
import random
from collections import deque
from typing import Any, Dict, List, Tuple

ALGORITHMS = ("louvain", "leiden", "walktrap", "infomap")


def _r(x: float) -> float:
    """A value rounded to 10 significant digits, for comparisons only."""
    return float(f"{x:.10g}")


def _adjacency(G) -> Tuple[List[Any], List[List[Tuple[int, float]]], List[float]]:
    """Nodes in insertion order, each one's neighbours (index, weight) in insertion order, its
    weighted degree. Self-loops are left out."""
    nodes = list(G.nodes)
    index = {u: i for i, u in enumerate(nodes)}
    adj: List[List[Tuple[int, float]]] = []
    for u in nodes:
        adj.append([(index[v], float(d.get("weight", 1.0)))
                    for v, d in G[u].items() if v != u])
    degree = [sum(w for _, w in nb) for nb in adj]
    return nodes, adj, degree


def _groups(nodes: List[Any], label: List[int]) -> List[set]:
    out: Dict[int, set] = {}
    for i, c in enumerate(label):
        out.setdefault(c, set()).add(nodes[i])
    return list(out.values())


def modularity(adj, degree, label, resolution: float = 1.0) -> float:
    """Newman's modularity of a labelling, summed node by node in index order."""
    two_m = sum(degree)
    if two_m == 0:
        return 0.0
    inside = 0.0
    for i, nb in enumerate(adj):
        for j, w in nb:
            if label[i] == label[j]:
                inside += w
    tot: Dict[int, float] = {}
    for i, k in enumerate(degree):
        tot[label[i]] = tot.get(label[i], 0.0) + k
    spread = sum(t * t for t in tot.values())
    return inside / two_m - resolution * spread / (two_m * two_m)


# Leiden

def _leiden_move(order, adj, K, comm, stot, m, gamma):
    """Fast local moving: a queue of nodes, each moved to its best community; a node that moves
    puts back in the queue its neighbours outside its new community."""
    queue = deque(order)
    queued = [True] * len(adj)
    next_id = max(comm) + 1 if comm else 0
    while queue:
        v = queue.popleft()
        queued[v] = False
        own = comm[v]
        coms: List[int] = []
        wts: Dict[int, float] = {}
        for j, w in adj[v]:
            c = comm[j]
            if c not in wts:
                coms.append(c)
                wts[c] = 0.0
            wts[c] += w
        stot[own] -= K[v]
        best, best_gain = own, _r(wts.get(own, 0.0) / m - gamma * stot[own] * K[v] / (2 * m * m))
        for c in coms:
            gain = _r(wts[c] / m - gamma * stot[c] * K[v] / (2 * m * m))
            if gain > best_gain:
                best, best_gain = c, gain
        if best_gain < 0:                       # alone is better: a new community
            best = next_id
            next_id += 1
            stot[best] = 0.0
        stot[best] = stot.get(best, 0.0) + K[v]
        if best != own:
            comm[v] = best
            for j, _ in adj[v]:
                if comm[j] != best and not queued[j]:
                    queue.append(j)
                    queued[j] = True


def _leiden_refine(order, adj, K, comm, m, gamma):
    """Inside each community, nodes still alone merged into the refined group of best gain, if
    both are well connected to the community. Returns the refined label of each node."""
    n = len(adj)
    ref = list(range(n))
    size = [1] * n
    tot = list(K)
    stot_c: Dict[int, float] = {}
    for v in range(n):
        stot_c[comm[v]] = stot_c.get(comm[v], 0.0) + K[v]
    # Weight from each refined group to the rest of its community.
    extern = [0.0] * n
    for v in range(n):
        extern[v] = sum(w for j, w in adj[v] if comm[j] == comm[v])
    for v in order:
        if size[ref[v]] > 1:
            continue
        C = comm[v]
        if _r(extern[v]) < _r(gamma * K[v] * (stot_c[C] - K[v]) / (2 * m)):
            continue
        coms: List[int] = []
        wts: Dict[int, float] = {}
        for j, w in adj[v]:
            if comm[j] != C or ref[j] == ref[v]:
                continue
            t = ref[j]
            if t not in wts:
                coms.append(t)
                wts[t] = 0.0
            wts[t] += w
        best, best_gain = -1, 0.0
        for t in coms:
            if _r(extern[t]) < _r(gamma * tot[t] * (stot_c[C] - tot[t]) / (2 * m)):
                continue
            gain = _r(wts[t] / m - gamma * K[v] * tot[t] / (2 * m * m))
            if gain > best_gain or (best < 0 and gain >= 0):
                best, best_gain = t, gain
        if best < 0:
            continue
        old = ref[v]
        extern[best] = extern[best] + extern[old] - 2 * wts[best]
        tot[best] += tot[old]
        size[best] += size[old]
        size[old] = 0
        ref[v] = best
    return ref


def _relabel(label: List[int]) -> List[int]:
    seen: Dict[int, int] = {}
    return [seen.setdefault(c, len(seen)) for c in label]


def leiden_labels(adj, degree, resolution: float = 1.0, seed: int = 20240101,
                  max_levels: int = 50) -> List[int]:
    n = len(adj)
    m = sum(degree) / 2
    if n == 0 or m == 0:
        return list(range(n))
    rng = random.Random(seed)
    members = [[i] for i in range(n)]
    K = list(degree)
    comm = list(range(n))
    for _ in range(max_levels):
        order = list(range(len(adj)))
        rng.shuffle(order)
        stot: Dict[int, float] = {}
        for v, c in enumerate(comm):
            stot[c] = stot.get(c, 0.0) + K[v]
        _leiden_move(order, adj, K, comm, stot, m, resolution)
        comm = _relabel(comm)
        if len(set(comm)) == len(adj):
            break
        ref = _relabel(_leiden_refine(order, adj, K, comm, m, resolution))
        k = max(ref) + 1
        new_members: List[List[int]] = [[] for _ in range(k)]
        new_K = [0.0] * k
        new_comm = [0] * k
        for v in range(len(adj)):
            new_members[ref[v]].extend(members[v])
            new_K[ref[v]] += K[v]
            new_comm[ref[v]] = comm[v]
        weights: List[Dict[int, float]] = [dict() for _ in range(k)]
        for v in range(len(adj)):
            a = ref[v]
            for j, w in adj[v]:
                b = ref[j]
                if a != b:
                    weights[a][b] = weights[a].get(b, 0.0) + w
        adj = [list(weights[a].items()) for a in range(k)]
        members, K, comm = new_members, new_K, new_comm
    label = [0] * n
    for v, group in enumerate(members):
        for i in group:
            label[i] = comm[v]
    return _relabel(label)


# Walktrap

def walktrap_labels(adj, degree, steps: int = 4) -> List[int]:
    import numpy as np

    n = len(adj)
    if n == 0:
        return []
    W = np.zeros((n, n))
    for i, nb in enumerate(adj):
        for j, w in nb:
            W[i, j] = w
    d = np.array(degree, dtype=float)
    alive = d > 0
    P = np.zeros((n, n))
    P[alive] = W[alive] / d[alive, None]
    Pt = np.linalg.matrix_power(P, steps)
    inv_d = np.where(alive, 1.0 / np.where(alive, d, 1.0), 0.0)

    vec: Dict[int, Any] = {i: Pt[i].copy() for i in range(n)}
    size: Dict[int, int] = {i: 1 for i in range(n)}
    label = list(range(n))
    neigh: Dict[int, set] = {i: {j for j, _ in adj[i] if j != i} for i in range(n)}

    def delta(a: int, b: int) -> float:
        diff = vec[a] - vec[b]
        r2 = float(np.sum(diff * diff * inv_d))
        return _r(size[a] * size[b] / (size[a] + size[b]) * r2 / n)

    pairs: Dict[Tuple[int, int], float] = {}
    for a in range(n):
        for b in neigh[a]:
            if a < b:
                pairs[(a, b)] = delta(a, b)
    best_label, best_q = list(label), _r(modularity(adj, degree, label))
    next_id = n
    while pairs:
        (a, b) = min(pairs, key=lambda p: (pairs[p], p))
        c = next_id
        next_id += 1
        vec[c] = (size[a] * vec[a] + size[b] * vec[b]) / (size[a] + size[b])
        size[c] = size[a] + size[b]
        neigh[c] = (neigh[a] | neigh[b]) - {a, b}
        for x in (a, b):
            for y in neigh.pop(x):
                if y not in (a, b):
                    neigh[y].discard(x)
                    neigh[y].add(c)
                pairs.pop((min(x, y), max(x, y)), None)
            del vec[x], size[x]
        for y in sorted(neigh[c]):
            pairs[(y, c)] = delta(y, c)
        label = [c if lab in (a, b) else lab for lab in label]
        q = _r(modularity(adj, degree, label))
        if q > best_q:
            best_label, best_q = list(label), q
    return _relabel(best_label)


# Infomap

def _plogp(p: float) -> float:
    return p * math.log2(p) if p > 0 else 0.0


def _codelength(links, p_node, label) -> float:
    """The two-level map equation, less the constant term of the node flows."""
    k = max(label) + 1
    p = [0.0] * k
    q = [0.0] * k
    for v, nb in enumerate(links):
        p[label[v]] += p_node[v]
        for j, w in nb:
            if label[j] != label[v]:
                q[label[v]] += w
    return (_plogp(sum(q)) - 2 * sum(_plogp(x) for x in q)
            + sum(_plogp(q[i] + p[i]) for i in range(k)))


def _infomap_moves(links, p_node, out_node, comm, rng) -> bool:
    """Moves each node to the neighbouring module that most shortens the description, from the
    modules `comm` (changed in place). True when a node moved."""
    size = len(links)
    k = max(comm) + 1 if comm else 0
    p_mod = [0.0] * max(k, size)
    q_mod = [0.0] * max(k, size)
    for v in range(size):
        p_mod[comm[v]] += p_node[v]
        for j, w in links[v]:
            if comm[j] != comm[v]:
                q_mod[comm[v]] += w
    sum_q = sum(q_mod)
    order = list(range(size))
    rng.shuffle(order)
    moved_any = False
    moved = True
    while moved:
        moved = False
        for v in order:
            own = comm[v]
            coms: List[int] = []
            wts: Dict[int, float] = {}
            for j, w in links[v]:
                c = comm[j]
                if c not in wts:
                    coms.append(c)
                    wts[c] = 0.0
                wts[c] += w
            w_own = wts.get(own, 0.0)
            # v taken out of its module.
            q_own_out = q_mod[own] - out_node[v] + 2 * w_own
            p_own_out = p_mod[own] - p_node[v]
            # Change of the module terms of v's old module once v leaves it.
            base = (- 2 * _plogp(q_own_out) + 2 * _plogp(q_mod[own])
                    + _plogp(q_own_out + p_own_out) - _plogp(q_mod[own] + p_mod[own]))
            best, best_delta = own, 0.0
            for c in coms:
                if c == own:
                    continue
                q_c_in = q_mod[c] + out_node[v] - 2 * wts[c]
                new_sum = sum_q - q_mod[own] + q_own_out - q_mod[c] + q_c_in
                d = (_plogp(new_sum) - _plogp(sum_q) + base
                     - 2 * _plogp(q_c_in) + 2 * _plogp(q_mod[c])
                     + _plogp(q_c_in + p_mod[c] + p_node[v])
                     - _plogp(q_mod[c] + p_mod[c]))
                d = _r(d)
                if d < best_delta and d < -1e-10:
                    best, best_delta = c, d
            if best != own:
                q_c_in = q_mod[best] + out_node[v] - 2 * wts[best]
                sum_q = sum_q - q_mod[own] + q_own_out - q_mod[best] + q_c_in
                q_mod[own], p_mod[own] = q_own_out, p_own_out
                q_mod[best], p_mod[best] = q_c_in, p_mod[best] + p_node[v]
                comm[v] = best
                moved = moved_any = True
    return moved_any


def _infomap_levels(links0, p0, start, rng, max_levels: int) -> List[int]:
    """Node moves from the modules `start`, then the modules merged level after level."""
    n = len(links0)
    members = [[i] for i in range(n)]
    links, p_node = links0, list(p0)
    comm = list(start)
    for _ in range(max_levels):
        size = len(links)
        out_node = [sum(w for _, w in nb) for nb in links]
        if not _infomap_moves(links, p_node, out_node, comm, rng) and len(links) < n:
            break
        comm = _relabel(comm)
        k = max(comm) + 1
        if k == size:
            break
        new_members: List[List[int]] = [[] for _ in range(k)]
        new_p = [0.0] * k
        weights: List[Dict[int, float]] = [dict() for _ in range(k)]
        for v in range(size):
            new_members[comm[v]].extend(members[v])
            new_p[comm[v]] += p_node[v]
            for j, w in links[v]:
                a, b = comm[v], comm[j]
                if a != b:
                    weights[a][b] = weights[a].get(b, 0.0) + w
        links = [list(weights[a].items()) for a in range(k)]
        members, p_node = new_members, new_p
        comm = list(range(k))
        if k == 1:
            break
    label = [0] * n
    for v, group in enumerate(members):
        for i in group:
            label[i] = v
    return _relabel(label)


def infomap_labels(adj, degree, seed: int = 20240101, trials: int = 5,
                   max_levels: int = 50) -> List[int]:
    """Infomap (Rosvall and Bergstrom 2008): the partition that minimises the two-level map
    equation of a random walk on the graph. Each trial moves nodes then merges modules, and is
    tuned again from its own modules until its description stops shortening; the shortest
    trial wins."""
    n = len(adj)
    two_m = sum(degree)
    if n == 0 or two_m == 0:
        return list(range(n))
    rng = random.Random(seed)
    # Flow of a random walk on an undirected graph: a node's share of the degrees.
    p_node = [k / two_m for k in degree]
    links = [[(j, w / two_m) for j, w in nb] for nb in adj]
    best_label: List[int] = []
    best_len = math.inf
    for _ in range(trials):
        label = _infomap_levels(links, p_node, list(range(n)), rng, max_levels)
        length = _r(_codelength(links, p_node, label))
        while True:
            tuned = _infomap_levels(links, p_node, label, rng, max_levels)
            tuned_len = _r(_codelength(links, p_node, tuned))
            if not tuned_len < length - 1e-10:
                break
            label, length = tuned, tuned_len
        if length < best_len - 1e-10:
            best_label, best_len = label, length
    return best_label


def detect(G, algorithm: str = "leiden", resolution: float = 1.0,
           seed: int = 20240101) -> List[set]:
    """The communities of a networkx graph by `algorithm` ("leiden", "walktrap", "infomap")."""
    nodes, adj, degree = _adjacency(G)
    if algorithm == "leiden":
        label = leiden_labels(adj, degree, resolution, seed)
    elif algorithm == "walktrap":
        label = walktrap_labels(adj, degree)
    elif algorithm == "infomap":
        label = infomap_labels(adj, degree, seed)
    else:
        raise ValueError(f"unknown community algorithm {algorithm!r}: use "
                         + ", ".join(ALGORITHMS))
    return _groups(nodes, label)
