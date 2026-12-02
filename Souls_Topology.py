\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
from dataclasses import dataclass
import argparse
import random
import numpy as np
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import minimum_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial.distance import cdist
CORNERS = np.array([(1, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)], dtype=float)
@dataclass
class LevelConfig:
    num_points: int = 1500
    complexity: int = 5
    num_rooms: int = 15
    room_length: int = 35
    num_enemies: int = 80
    spatial_thresh: float = 12.0
    index_gap: int = 150
    lock_threshold: int = 400
    shortcut_window: int = 20
    shortcut_separation: int = 100
    spoke_index_gap: int = 250
    num_spokes: int = 3
    overlap_min_gap: int = 60
    resolve_overlap: bool = True
    repulsion_iters: int = 40
    repulsion_step: float = 0.35
    repulsion_margin: float = 0.15
    shortcut_mode: str = "greedy"
    shortcut_budget: int = 4
def circ_gap(a, b, n):
    d = np.abs(np.asarray(a) - np.asarray(b)) % n
    return np.minimum(d, n - d)
def generate_complex_labyrinth_knot(num_points=1500, complexity=5, seed=None):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    pts = np.zeros((num_points, 3))
    for _ in range(complexity):
        f = rng.integers(1, 6, 3)
        a = rng.uniform(-6, 6, 3)
        p = rng.uniform(0, 2 * np.pi, 3)
        for k in range(3):
            pts[:, k] += a[k] * np.cos(f[k] * t + p[k])
    return pts
def arc_data(points):
    seg = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    return seg, cum[:-1], cum[-1]
def writhe(points, block_size=256):
    P = points
    Q = np.roll(points, -1, axis=0)
    N = len(P)
    total = 0.0
    def unit(v):
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        return np.divide(v, n, out=np.zeros_like(v), where=n > 1e-14)
    for i0 in range(0, N, block_size):
        i1 = min(i0 + block_size, N)
        ii = np.arange(i0, i1)[:, None]
        for j0 in range(i0, N, block_size):
            j1 = min(j0 + block_size, N)
            jj = np.arange(j0, j1)[None, :]
            mask = (jj >= ii + 2) & ((jj + 1) % N != ii)
            if not mask.any():
                continue
            bi, bj = np.where(mask)
            idx_i, idx_j = i0 + bi, j0 + bj
            x1, x2 = P[idx_i], Q[idx_i]
            x3, x4 = P[idx_j], Q[idx_j]
            r12, r13, r14 = x2 - x1, x3 - x1, x4 - x1
            r23, r24, r34 = x3 - x2, x4 - x2, x4 - x3
            n1 = unit(np.cross(r13, r14))
            n2 = unit(np.cross(r14, r24))
            n3 = unit(np.cross(r24, r23))
            n4 = unit(np.cross(r23, r13))
            asin = lambda a, b: np.arcsin(np.clip(np.einsum("ij,ij->i", a, b), -1.0, 1.0))
            omega = asin(n1, n2) + asin(n2, n3) + asin(n3, n4) + asin(n4, n1)
            sign = np.sign(np.einsum("ij,ij->i", np.cross(r34, r12), r13))
            total += np.sum(omega * sign)
    return total / (2.0 * np.pi)
def _find_planar_crossings(points, block_size=256):
    R = np.array([
        [0.86231887, -0.45399050, 0.22427319],
        [0.49809735,  0.84427858, -0.19770492],
        [-0.09983342, 0.28191529, 0.95422976],
    ])
    rot = points @ R.T
    P2, Q2 = rot[:, :2], np.roll(rot[:, :2], -1, axis=0)
    Pz, Qz = rot[:, 2], np.roll(rot[:, 2], -1)
    N = len(points)
    crossings = []
    for i0 in range(0, N, block_size):
        i1 = min(i0 + block_size, N)
        ii = np.arange(i0, i1)[:, None]
        for j0 in range(i0, N, block_size):
            j1 = min(j0 + block_size, N)
            jj = np.arange(j0, j1)[None, :]
            mask = (jj >= ii + 2) & ((jj + 1) % N != ii)
            if not mask.any():
                continue
            bi, bj = np.where(mask)
            idx_i, idx_j = i0 + bi, j0 + bj
            d1 = Q2[idx_i] - P2[idx_i]
            d2 = Q2[idx_j] - P2[idx_j]
            denom = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
            valid = np.abs(denom) > 1e-12
            if not valid.any():
                continue
            idx_i, idx_j, d1, d2, denom = idx_i[valid], idx_j[valid], d1[valid], d2[valid], denom[valid]
            delta = P2[idx_j] - P2[idx_i]
            s = (delta[:, 0] * d2[:, 1] - delta[:, 1] * d2[:, 0]) / denom
            u = (delta[:, 0] * d1[:, 1] - delta[:, 1] * d1[:, 0]) / denom
            hit = (s > 1e-9) & (s < 1.0 - 1e-9) & (u > 1e-9) & (u < 1.0 - 1e-9)
            if not hit.any():
                continue
            idx_i, idx_j, s, u, denom = idx_i[hit], idx_j[hit], s[hit], u[hit], denom[hit]
            zi = Pz[idx_i] + s * (Qz[idx_i] - Pz[idx_i])
            zj = Pz[idx_j] + u * (Qz[idx_j] - Pz[idx_j])
            for k in range(len(idx_i)):
                pi, pj = idx_i[k] + float(s[k]), idx_j[k] + float(u[k])
                if zi[k] > zj[k]:
                    sgn = 1 if denom[k] > 0 else -1
                    crossings.append((pi, pj, sgn))
                else:
                    sgn = 1 if -denom[k] > 0 else -1
                    crossings.append((pj, pi, sgn))
    return crossings
def alexander_polynomial(points, block_size=256):
\
\
\
\
    crossings = _find_planar_crossings(points, block_size=block_size)
    C = len(crossings)
    if C < 3:
        return [1], C
    under_sorted = sorted(range(C), key=lambda k: crossings[k][1])
    under_pos = np.array([crossings[k][1] for k in under_sorted])
    import bisect
    def arc_of(pos):
        idx = bisect.bisect_right(under_pos, pos)
        return idx % C
    M_const = np.zeros((C, C), dtype=np.complex128)
    M_t = np.zeros((C, C), dtype=np.complex128)
    for row, orig_idx in enumerate(under_sorted):
        over_p, _, sgn = crossings[orig_idx]
        a_over = arc_of(over_p)
        a_in = row
        a_out = (row + 1) % C
        if sgn > 0:
            M_const[row, a_over] += 1.0
            M_t[row, a_over] -= 1.0
            M_t[row, a_in] += 1.0
            M_const[row, a_out] -= 1.0
        else:
            M_const[row, a_over] += 1.0
            M_t[row, a_over] -= 1.0
            M_const[row, a_in] -= 1.0
            M_t[row, a_out] += 1.0
    Ac = M_const[1:, 1:]
    At = M_t[1:, 1:]
    from scipy.linalg import det as sp_det
    M_pts = C + 2
    z = np.exp(-2j * np.pi * np.arange(M_pts) / M_pts)
    vals = np.array([sp_det(Ac + zk * At, check_finite=False) for zk in z])
    coeffs = np.round(np.fft.ifft(vals).real).astype(int)
    nz = np.nonzero(coeffs)[0]
    if len(nz) == 0:
        return [1], C
    coeffs = coeffs[nz[0]:nz[-1] + 1]
    if coeffs[0] < 0:
        coeffs = -coeffs
    return coeffs.tolist(), C
def format_alexander(coeffs):
    if coeffs == [1]:
        return "1 (unknot)"
    terms = []
    for p, c in enumerate(coeffs):
        if c == 0:
            continue
        sign = "-" if c < 0 else ("+" if terms else "")
        ac = abs(c)
        if p == 0:
            body = str(ac)
        elif p == 1:
            body = "t" if ac == 1 else f"{ac}t"
        else:
            body = f"t^{p}" if ac == 1 else f"{ac}t^{p}"
        terms.append(f"{sign} {body}".strip() if not terms else f" {sign} {body}")
    return "".join(terms)
def _transport(n_prev, v1, v2):
    c = np.dot(v1, v2)
    if c < -0.99999:
        return n_prev
    n = n_prev - (np.dot(n_prev, v2) / (1.0 + c)) * (v1 + v2)
    return n / np.linalg.norm(n)
def compute_bishop_frame(points, close_frame=True):
\
\
\
\
    N = len(points)
    T = np.roll(points, -1, axis=0) - points
    T = T / np.linalg.norm(T, axis=1)[:, None]
    U = np.zeros((N, 3))
    t0 = T[0]
    arb = np.array([0.0, 1.0, 0.0]) if abs(t0[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
    U[0] = np.cross(t0, arb)
    U[0] /= np.linalg.norm(U[0])
    for i in range(1, N):
        U[i] = _transport(U[i - 1], T[i - 1], T[i])
    n_end = _transport(U[-1], T[-1], T[0])
    b0 = np.cross(T[0], U[0])
    theta = np.arctan2(np.dot(n_end, b0), np.dot(n_end, U[0]))
    if close_frame:
        alpha = -theta * np.arange(N) / N
        c, s = np.cos(alpha)[:, None], np.sin(alpha)[:, None]
        U = U * c + np.cross(T, U) * s
    V = np.cross(T, U)
    return T, U, V, theta
def seam_mismatch(T, U):
    return float(np.linalg.norm(_transport(U[-1], T[-1], T[0]) - U[0]))
def wrap_pi(x):
    return (x + np.pi) % (2 * np.pi) - np.pi
def compute_room_step_function(num_points, num_rooms=15, room_length=35):
    idx = np.arange(num_points)
    is_room = ((idx * num_rooms) % num_points) < room_length * num_rooms
    widths = np.where(is_room, 1.8, 0.4)
    heights = np.where(is_room, 1.2, 0.6)
    k = 5
    window = np.ones(k) / k
    pad = k // 2
    widths = np.convolve(np.pad(widths, pad, mode="wrap"), window, mode="valid")
    heights = np.convolve(np.pad(heights, pad, mode="wrap"), window, mode="valid")
    centers = ((np.arange(num_rooms) * num_points) // num_rooms + room_length // 2) % num_points
    return widths, heights, centers
def resolve_tube_overlaps(points, widths, heights, min_gap=60, iters=40, step=0.35, margin=0.15):
\
\
\
    pts = points.copy()
    N = len(pts)
    idx = np.arange(N)
    non_neighbour = circ_gap(idx[:, None], idx[None, :], N) >= min_gap
    r = np.sqrt(widths ** 2 + heights ** 2)
    target = (r[:, None] + r[None, :] + margin)
    k_rad = 12
    kx = np.arange(-k_rad, k_rad + 1)
    kernel = np.exp(-0.5 * (kx / 5.0) ** 2)
    kernel /= kernel.sum()
    for _ in range(iters):
        D = cdist(pts, pts)
        viol = non_neighbour & (D < target)
        if not viol.any():
            break
        diff = pts[:, None, :] - pts[None, :, :]
        safe_d = np.where(D > 1e-6, D, 1e-6)
        overlap = np.where(viol, (target - D) / safe_d, 0.0)
        force = np.einsum("ij,ijk->ik", overlap, diff)
        fnorm = np.linalg.norm(force, axis=1, keepdims=True)
        force = np.where(fnorm > 2.0, force * (2.0 / np.maximum(fnorm, 1e-12)), force)
        smooth_force = np.zeros_like(force)
        for c in range(3):
            padded = np.pad(force[:, c], k_rad, mode="wrap")
            smooth_force[:, c] = np.convolve(padded, kernel, mode="valid")
        pts += step * smooth_force
    return pts
def _orient_one_way(i, j, start_idx, N):
    pi = (i - start_idx) % N
    pj = (j - start_idx) % N
    return (i, j) if pi > pj else (j, i)
def find_directed_intersections(D, spatial_thresh=12.0, index_gap=150, lock_threshold=400,
                                window=20, separation=100, start_idx=0):
\
\
\
    N = D.shape[0]
    idx = np.arange(N)
    gap = circ_gap(idx[:, None], idx[None, :], N)
    local_min = D == minimum_filter(D, size=2 * window + 1, mode="wrap")
    mask = (gap >= index_gap) & (D < spatial_thresh) & local_min
    ii, jj = np.where(np.triu(mask, k=1))
    order = np.argsort(D[ii, jj])
    chosen, standard, one_way = [], [], []
    for k in order:
        i, j = int(ii[k]), int(jj[k])
        if any(circ_gap(e, p, N) < separation for p in (i, j) for e in chosen):
            continue
        chosen += [i, j]
        if gap[i, j] > lock_threshold:
            one_way.append(_orient_one_way(i, j, start_idx, N))
        else:
            standard.append((i, j))
    return standard, one_way
def find_budgeted_shortcuts(points, L, cum, D, hub, budget=4, spatial_thresh=12.0,
                            index_gap=150, lock_threshold=400, window=20, separation=100,
                            start_idx=0):
\
\
\
\
    N = D.shape[0]
    idx = np.arange(N)
    gap = circ_gap(idx[:, None], idx[None, :], N)
    local_min = D == minimum_filter(D, size=2 * window + 1, mode="wrap")
    mask = (gap >= index_gap) & (D < spatial_thresh) & local_min
    ii, jj = np.where(np.triu(mask, k=1))
    candidates = [(int(ii[k]), int(jj[k])) for k in range(len(ii))]
    chosen_endpoints = []
    standard, one_way = [], []
    for _ in range(budget):
        best_pair = None
        best_dist = np.inf
        for (i, j) in candidates:
            if any(circ_gap(e, p, N) < separation for p in (i, j) for e in chosen_endpoints):
                continue
            is_oneway = gap[i, j] > lock_threshold
            ow_edge = _orient_one_way(i, j, start_idx, N) if is_oneway else None
            test_std = standard + ([] if is_oneway else [(i, j)])
            test_ow = one_way + ([ow_edge] if is_oneway else [])
            d = max_dist_to_hub(N, build_graph(points, L, cum, test_std, test_ow, []), hub)
            if d < best_dist:
                best_dist = d
                best_pair = (i, j, is_oneway, ow_edge)
        if best_pair is None:
            break
        i, j, is_oneway, ow_edge = best_pair
        chosen_endpoints += [i, j]
        if is_oneway:
            one_way.append(ow_edge)
        else:
            standard.append((i, j))
    return standard, one_way
def designate_hub_and_spokes(points, D, room_centers, index_gap=250, num_spokes=3):
\
    N = len(points)
    centroid = points.mean(axis=0)
    hub = int(room_centers[np.argmin(np.linalg.norm(points[room_centers] - centroid, axis=1))])
    start = hub + index_gap
    order = (start + np.arange(N - 2 * index_gap + 1)) % N
    spokes = []
    for chunk in np.array_split(order, num_spokes):
        if len(chunk):
            spokes.append((hub, int(chunk[np.argmin(D[hub, chunk])])))
    return hub, spokes
def generate_main_architecture(points, normals, binormals, widths, heights):
    cw = CORNERS[None, :, 0] * widths[:, None]
    ch = CORNERS[None, :, 1] * heights[:, None]
    P = points[:, None, :] + cw[:, :, None] * normals[:, None, :] + ch[:, :, None] * binormals[:, None, :]
    return P[..., 0], P[..., 1], P[..., 2]
def generate_cross_halls(points, shortcuts, w=0.4, h=0.6, steps=10):
    halls = []
    for (i, j) in shortcuts:
        p1, p2 = points[i], points[j]
        spine = p1 + np.linspace(0, 1, steps)[:, None] * (p2 - p1)
        d = (p2 - p1) / np.linalg.norm(p2 - p1)
        arb = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([0, 1.0, 0])
        n = np.cross(d, arb)
        n /= np.linalg.norm(n)
        b = np.cross(d, n)
        offs = CORNERS[:, 0:1] * w * n + CORNERS[:, 1:2] * h * b
        P = spine[:, None, :] + offs[None, :, :]
        halls.append((P[..., 0], P[..., 1], P[..., 2]))
    return halls
def spawn_entities(points, normals, binormals, widths, heights, rng, num_enemies=80,
                   deg=None, dist_to_hub=None):
    N = len(points)
    weights = np.ones(N, dtype=float)
    dist_norm = np.zeros(N, dtype=float)
    if dist_to_hub is not None and np.isfinite(dist_to_hub).all() and dist_to_hub.max() > 0:
        dist_norm = dist_to_hub / dist_to_hub.max()
        weights += 0.8 * dist_norm
    if deg is not None:
        weights += 0.7 * (deg >= 3)
    probs = weights / weights.sum()
    minions, bosses = [], []
    for idx in rng.choice(N, size=num_enemies, replace=False, p=probs):
        is_room = widths[idx] > 1.0
        rw = rng.uniform(-widths[idx] * 0.8, widths[idx] * 0.8)
        pt = points[idx] + rw * normals[idx] - 0.9 * heights[idx] * binormals[idx]
        boss_p = 0.15 + 0.35 * dist_norm[idx]
        (bosses if (is_room and rng.random() < boss_p) else minions).append(pt)
    return np.array(minions), np.array(bosses)
def build_graph(points, L, cum, standard, oneway, spokes):
\
    N = len(points)
    edges = []
    for k in range(N):
        w = (cum[(k + 1) % N] - cum[k]) % L
        edges.append((k, (k + 1) % N, float(w), False))
    for group, directed in ((standard, False), (spokes, False), (oneway, True)):
        for (u, v) in group:
            edges.append((int(u), int(v), float(np.linalg.norm(points[u] - points[v])), directed))
    return edges
def vertex_degrees(N, edges):
    deg = np.zeros(N, dtype=int)
    for a, b, _, _ in edges:
        deg[a] += 1
        deg[b] += 1
    return deg
def betti_and_degree(N, edges):
    rows = [e[0] for e in edges]
    cols = [e[1] for e in edges]
    A = coo_matrix((np.ones(len(edges)), (rows, cols)), shape=(N, N))
    C, _ = connected_components(A, directed=False)
    deg = vertex_degrees(N, edges)
    return len(edges) - N + C, C, int(deg.min())
def distances_to_hub(N, edges, hub):
    best = {}
    for a, b, w, directed in edges:
        for (u, v) in (((a, b),) if directed else ((a, b), (b, a))):
            best[(u, v)] = min(w, best.get((u, v), np.inf))
    r = [k[0] for k in best]
    c = [k[1] for k in best]
    M = coo_matrix((list(best.values()), (r, c)), shape=(N, N)).tocsr()
    return dijkstra(M.T, directed=True, indices=hub)
def max_dist_to_hub(N, edges, hub):
    return float(distances_to_hub(N, edges, hub).max())
def tube_overlap_fraction(D, widths, heights, min_gap=60):
    N = D.shape[0]
    idx = np.arange(N)
    r = np.sqrt(widths ** 2 + heights ** 2)
    bad = (circ_gap(idx[:, None], idx[None, :], N) >= min_gap) & (D < r[:, None] + r[None, :])
    return float(bad.any(axis=1).mean())
def generate_level(seed, cfg=None):
    if cfg is None:
        cfg = LevelConfig()
    rng = np.random.default_rng(seed)
    pts = generate_complex_labyrinth_knot(cfg.num_points, complexity=cfg.complexity, seed=seed)
    widths, heights, centers = compute_room_step_function(
        cfg.num_points, cfg.num_rooms, room_length=cfg.room_length
    )
    D_raw = cdist(pts, pts)
    overlap_raw = tube_overlap_fraction(D_raw, widths, heights, min_gap=cfg.overlap_min_gap)
    if cfg.resolve_overlap:
        pts = resolve_tube_overlaps(
            pts, widths, heights,
            min_gap=cfg.overlap_min_gap,
            iters=cfg.repulsion_iters,
            step=cfg.repulsion_step,
            margin=cfg.repulsion_margin,
        )
    T, U_raw, _, theta = compute_bishop_frame(pts, close_frame=False)
    seam_raw = seam_mismatch(T, U_raw)
    T, U, V, _ = compute_bishop_frame(pts, close_frame=True)
    seam_closed = seam_mismatch(T, U)
    D = cdist(pts, pts)
    seg, cum, L = arc_data(pts)
    N = cfg.num_points
    hub, spokes = designate_hub_and_spokes(
        pts, D, centers, index_gap=cfg.spoke_index_gap, num_spokes=cfg.num_spokes
    )
    dist_spokes_vec = distances_to_hub(N, build_graph(pts, L, cum, [], [], spokes), hub)
    start_idx = int(np.argmax(dist_spokes_vec))
    if cfg.shortcut_mode == "budgeted":
        standard, oneway = find_budgeted_shortcuts(
            pts, L, cum, D, hub,
            budget=cfg.shortcut_budget,
            spatial_thresh=cfg.spatial_thresh,
            index_gap=cfg.index_gap,
            lock_threshold=cfg.lock_threshold,
            window=cfg.shortcut_window,
            separation=cfg.shortcut_separation,
            start_idx=start_idx,
        )
    else:
        standard, oneway = find_directed_intersections(
            D,
            spatial_thresh=cfg.spatial_thresh,
            index_gap=cfg.index_gap,
            lock_threshold=cfg.lock_threshold,
            window=cfg.shortcut_window,
            separation=cfg.shortcut_separation,
            start_idx=start_idx,
        )
    wr = writhe(pts)
    hol_err = abs(wrap_pi(theta - 2 * np.pi * wr))
    edges_all = build_graph(pts, L, cum, standard, oneway, spokes)
    b1, C, mindeg = betti_and_degree(N, edges_all)
    m = len(standard) + len(oneway) + len(spokes)
    assert C == 1 and b1 == 1 + m, "Betti number identity failed (graph disconnected or b1 != 1 + m)"
    assert mindeg >= 2, "dead end detected in the graph"
    dist_all_vec = distances_to_hub(N, edges_all, hub)
    deg_vec = vertex_degrees(N, edges_all)
    minions, bosses = spawn_entities(
        pts, U, V, widths, heights, rng, num_enemies=cfg.num_enemies,
        deg=deg_vec, dist_to_hub=dist_all_vec,
    )
    d_spine = max_dist_to_hub(N, build_graph(pts, L, cum, [], [], []), hub)
    d_locked = max_dist_to_hub(N, build_graph(pts, L, cum, standard, [], []), hub)
    d_unlocked = max_dist_to_hub(N, build_graph(pts, L, cum, standard, oneway, []), hub)
    d_spokes = float(dist_spokes_vec.max())
    d_all = float(dist_all_vec.max())
    anchors = np.array(sorted([hub] + [s[1] for s in spokes]))
    arcs = np.diff(np.concatenate([cum[anchors], [cum[anchors[0]] + L]]))
    ell = max(np.linalg.norm(pts[a] - pts[b]) for a, b in spokes)
    bound = float(arcs.max() / 2 + ell)
    assert d_spokes <= bound + 1e-9, "spoke distance bound (Prop. 6.1) violated"
    alex_coeffs, crossings = alexander_polynomial(pts)
    return {
        "seed": seed, "pts": pts, "U": U, "V": V, "widths": widths, "heights": heights,
        "standard": standard, "oneway": oneway, "hub": hub, "start": start_idx, "spokes": spokes,
        "minions": minions, "bosses": bosses, "L": L, "centers": centers,
        "wr": wr, "theta": theta, "hol_err": hol_err,
        "alexander": alex_coeffs, "crossings": crossings,
        "seam_raw": seam_raw, "seam_closed": seam_closed,
        "b1": b1, "C": C, "mindeg": mindeg, "m": m,
        "d_spine": d_spine, "d_locked": d_locked, "d_unlocked": d_unlocked,
        "d_spokes": d_spokes, "d_all": d_all, "bound": bound,
        "overlap_raw": overlap_raw,
        "overlap": tube_overlap_fraction(D, widths, heights, min_gap=cfg.overlap_min_gap),
    }
def print_report(r):
    print(f"Seed: {r['seed']}   spine length L = {r['L']:.1f}")
    print(f"Rooms: {len(r['centers'])}   standard halls: {len(r['standard'])}   "
          f"one-way doors: {len(r['oneway'])}   spokes: {len(r['spokes'])}")
    print(f"Graph: b1 = {r['b1']} (= 1 + {r['m']} attached 1-cells, verified), C = {r['C']}, "
          f"minimum degree {r['mindeg']}")
    print(f"Holonomy: writhe {r['wr']:+.3f}, theta {r['theta']:+.3f} rad, "
          f"|theta - 2*pi*Wr| mod 2*pi = {r['hol_err']:.2e}")
    print(f"Knot invariant: crossings = {r['crossings']}, Alexander Delta(t) = {format_alexander(r['alexander'])}")
    print(f"Frame seam mismatch: {r['seam_raw']:.3f} (raw Bishop) -> {r['seam_closed']:.1e} (closed)")
    print(f"Max walking distance to hub: spine only {r['d_spine']:.1f} | standard halls {r['d_locked']:.1f} | "
          f"+ unlocked one-way doors {r['d_unlocked']:.1f} | spokes only {r['d_spokes']:.1f} "
          f"(bound {r['bound']:.1f}) | everything {r['d_all']:.1f}")
    print(f"Tube overlap: {100 * r['overlap_raw']:.1f}% (raw) -> {100 * r['overlap']:.1f}% (resolved)")
def results_table(first_seed, trials, cfg=None):
    cols = ("seed", "halls", "1-way", "b1", "Wr", "spine", "unlocked", "spokes", "bound", "all", "overlap%")
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    rs = []
    for s in range(first_seed, first_seed + trials):
        r = generate_level(s, cfg=cfg)
        rs.append(r)
        print(f"| {s} | {len(r['standard'])} | {len(r['oneway'])} | {r['b1']} | {r['wr']:+.2f} | "
              f"{r['d_spine']:.0f} | {r['d_unlocked']:.0f} | {r['d_spokes']:.0f} | {r['bound']:.0f} | "
              f"{r['d_all']:.0f} | {100 * r['overlap']:.0f} |")
    f = lambda k: np.array([r[k] for r in rs], dtype=float)
    ratio = f("d_spokes") / f("bound")
    print(f"\nSummary over {trials} seeds (all invariants asserted on every level):")
    print(f"  1-cells m: mean {f('m').mean():.1f}; b1 in [{f('b1').min():.0f}, {f('b1').max():.0f}]; "
          f"levels with no standard hall: {sum(len(r['standard']) == 0 for r in rs)}")
    print(f"  writhe in [{f('wr').min():+.2f}, {f('wr').max():+.2f}]; levels with |Wr - nearest integer| < 0.05: "
          f"{int(np.sum(np.abs(f('wr') - np.round(f('wr'))) < 0.05))}")
    print(f"  holonomy error: max {f('hol_err').max():.1e} rad; seam mismatch: median {np.median(f('seam_raw')):.2f} "
          f"(raw) -> max {f('seam_closed').max():.1e} (closed)")
    print(f"  mean max distance to hub: spine {f('d_spine').mean():.0f}, standard halls {f('d_locked').mean():.0f}, "
          f"+ one-way doors {f('d_unlocked').mean():.0f}, spokes only {f('d_spokes').mean():.0f}, "
          f"everything {f('d_all').mean():.0f}  (reduction {100 * (1 - f('d_all').mean() / f('d_spine').mean()):.0f}%)")
    print(f"  spokes-only distance / bound: mean {100 * ratio.mean():.0f}%, max {100 * ratio.max():.1f}%")
    print(f"  tube overlap: raw mean {100 * f('overlap_raw').mean():.1f}% -> resolved mean {100 * f('overlap').mean():.1f}%, "
          f"range [{100 * f('overlap').min():.0f}%, {100 * f('overlap').max():.0f}%]")
def plot_level(r, out="discrete_architecture_hub.pdf", show=True):
    pts, widths = r["pts"], r["widths"]
    X, Y, Z = generate_main_architecture(pts, r["U"], r["V"], widths, r["heights"])
    fig = plt.figure(figsize=(18, 9))
    ax = fig.add_subplot(121, projection="3d")
    prog = np.repeat((np.arange(len(pts)) / len(pts))[:, None], X.shape[1], axis=1)
    colors = cm.plasma(prog)
    colors[:, :, 3] = np.repeat(np.where(widths > 1.0, 0.55, 0.08)[:, None], X.shape[1], axis=1)
    ax.plot_surface(X, Y, Z, facecolors=colors, edgecolor="black", linewidth=0.1)
    for hx, hy, hz in generate_cross_halls(pts, r["standard"]):
        ax.plot_surface(hx, hy, hz, color="cyan", alpha=0.25, edgecolor="black", linewidth=0.2)
    for hx, hy, hz in generate_cross_halls(pts, r["spokes"]):
        ax.plot_surface(hx, hy, hz, color="gold", alpha=0.85, edgecolor="black", linewidth=0.5)
    for hx, hy, hz in generate_cross_halls(pts, r["oneway"]):
        ax.plot_surface(hx, hy, hz, color="magenta", alpha=0.65, edgecolor="white", linewidth=0.5)
    for (late, early) in r["oneway"]:
        a, b = pts[late], pts[early]
        d = b - a
        ax.quiver(*(a + 0.35 * d), *(0.3 * d), color="black", linewidth=2, arrow_length_ratio=0.6)
    if len(r["minions"]):
        ax.scatter(r["minions"][:, 0], r["minions"][:, 1], r["minions"][:, 2],
                   color="lime", s=15, edgecolors="black")
    if len(r["bosses"]):
        ax.scatter(r["bosses"][:, 0], r["bosses"][:, 1], r["bosses"][:, 2],
                   color="red", marker="D", s=130, edgecolors="white", linewidth=1.8)
    ax.scatter(*pts[r["hub"]], color="gold", marker="*", s=700, edgecolors="black", linewidth=2)
    ax.set_axis_off()
    ax.set_box_aspect([1, 1, 1])
    ax.set_title(f"3D Extruded Level (Seed {r['seed']}, Overlap {100*r['overlap']:.1f}%)", fontsize=13)
    ax2 = fig.add_subplot(122, projection="3d")
    closed_pts = np.vstack([pts, pts[0]])
    ax2.plot(closed_pts[:, 0], closed_pts[:, 1], closed_pts[:, 2], color="#3b4cc0", linewidth=1.6, alpha=0.8)
    for (u, v) in r["standard"]:
        ax2.plot([pts[u, 0], pts[v, 0]], [pts[u, 1], pts[v, 1]], [pts[u, 2], pts[v, 2]],
                 color="cyan", linewidth=2.5)
    for (u, v) in r["spokes"]:
        ax2.plot([pts[u, 0], pts[v, 0]], [pts[u, 1], pts[v, 1]], [pts[u, 2], pts[v, 2]],
                 color="gold", linewidth=2.8)
    for (late, early) in r["oneway"]:
        ax2.plot([pts[late, 0], pts[early, 0]], [pts[late, 1], pts[early, 1]], [pts[late, 2], pts[early, 2]],
                 color="magenta", linewidth=2.5)
        a, b = pts[late], pts[early]
        d = b - a
        ax2.quiver(*(a + 0.35 * d), *(0.3 * d), color="black", linewidth=1.8, arrow_length_ratio=0.5)
    ax2.scatter(*pts[r["hub"]], color="gold", marker="*", s=700, edgecolors="black", linewidth=2)
    ax2.set_axis_off()
    ax2.set_box_aspect([1, 1, 1])
    ax2.set_title(f"1D CW-Complex Graph (b1 = {r['b1']}, Max Dist = {r['d_all']:.1f})", fontsize=13)
    fig.legend(handles=[
        Patch(facecolor="cyan", alpha=0.5, edgecolor="black", label="Standard hall"),
        Patch(facecolor="magenta", alpha=0.7, edgecolor="white", label="One-way door (arrow = direction)"),
        Patch(facecolor="gold", alpha=0.85, edgecolor="black", label="Hub elevator (spoke)"),
        Line2D([], [], marker="o", color="w", markerfacecolor="lime", markeredgecolor="black", label="Minion / patrol"),
        Line2D([], [], marker="D", color="w", markerfacecolor="red", markeredgecolor="white", markersize=10, label="Boss"),
        Line2D([], [], marker="*", color="w", markerfacecolor="gold", markeredgecolor="black", markersize=18, label="Central hub (bonfire)"),
    ], loc="lower center", ncol=3, fontsize=11, frameon=True)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(out, format="pdf", bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
def export_html(r, out="level_3d.html"):
    import plotly.graph_objects as go
    pts = r["pts"]
    closed_pts = np.vstack([pts, pts[0]])
    prog = np.linspace(0, 1, len(closed_pts))
    traces = [
        go.Scatter3d(
            x=closed_pts[:, 0], y=closed_pts[:, 1], z=closed_pts[:, 2],
            mode="lines",
            line=dict(color=prog, colorscale="Plasma", width=6),
            name="Spine loop",
        )
    ]
    c_idx = r["centers"]
    traces.append(go.Scatter3d(
        x=pts[c_idx, 0], y=pts[c_idx, 1], z=pts[c_idx, 2],
        mode="markers",
        marker=dict(size=6, color="rgba(180,180,255,0.6)", line=dict(width=1, color="black")),
        name="Rooms",
    ))
    def add_segments(pairs, color, name, width=5):
        if not pairs:
            return
        xs, ys, zs = [], [], []
        for u, v in pairs:
            xs += [pts[u, 0], pts[v, 0], None]
            ys += [pts[u, 1], pts[v, 1], None]
            zs += [pts[u, 2], pts[v, 2], None]
        traces.append(go.Scatter3d(
            x=xs, y=ys, z=zs, mode="lines",
            line=dict(color=color, width=width), name=name,
        ))
    add_segments(r["standard"], "cyan", "Standard halls", width=6)
    add_segments(r["oneway"], "magenta", "One-way doors", width=6)
    add_segments(r["spokes"], "gold", "Hub elevators (spokes)", width=7)
    if len(r["minions"]):
        traces.append(go.Scatter3d(
            x=r["minions"][:, 0], y=r["minions"][:, 1], z=r["minions"][:, 2],
            mode="markers", marker=dict(size=3, color="lime"), name="Minions",
        ))
    if len(r["bosses"]):
        traces.append(go.Scatter3d(
            x=r["bosses"][:, 0], y=r["bosses"][:, 1], z=r["bosses"][:, 2],
            mode="markers", marker=dict(size=7, color="red", symbol="diamond"), name="Bosses",
        ))
    hub_pt = pts[r["hub"]]
    traces.append(go.Scatter3d(
        x=[hub_pt[0]], y=[hub_pt[1]], z=[hub_pt[2]],
        mode="markers", marker=dict(size=12, color="gold", line=dict(width=2, color="black")),
        name="Central hub (bonfire)",
    ))
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"Knot Souls Interactive Level (Seed {r['seed']}, b1={r['b1']}, Overlap={100*r['overlap']:.1f}%)",
        scene=dict(aspectmode="data"),
        margin=dict(l=0, r=0, b=0, t=40),
    )
    fig.write_html(out, include_plotlyjs="cdn")
def _portal_faces(r):
    pts, U, V = r["pts"], r["U"], r["V"]
    N = len(pts)
    portals = set()
    for group in (r["standard"], r["spokes"], r["oneway"]):
        for (u, v) in group:
            for p, q in ((u, v), (v, u)):
                d = pts[q] - pts[p]
                du, dv = float(np.dot(d, U[p])), float(np.dot(d, V[p]))
                if abs(du) >= abs(dv):
                    wall = 0 if du >= 0 else 2
                else:
                    wall = 1 if dv >= 0 else 3
                portals.add(((p - 1) % N, wall))
                portals.add((p % N, wall))
    return portals
def export_obj(r, out="level_mesh.obj", open_portals=True):
    pts = r["pts"]
    X, Y, Z = generate_main_architecture(pts, r["U"], r["V"], r["widths"], r["heights"])
    N = len(pts)
    portals = _portal_faces(r) if open_portals else set()
    verts = []
    faces = []
    v_offset = 1
    for i in range(N):
        for c in range(4):
            verts.append((X[i, c], Y[i, c], Z[i, c]))
    for i in range(N):
        i_next = (i + 1) % N
        for c in range(4):
            if (i, c) in portals:
                continue
            c_next = (c + 1) % 4
            a = v_offset + i * 4 + c
            b = v_offset + i * 4 + c_next
            d = v_offset + i_next * 4 + c_next
            e = v_offset + i_next * 4 + c
            faces.append((a, b, d, e))
    v_offset += N * 4
    for group in (r["standard"], r["spokes"], r["oneway"]):
        for hx, hy, hz in generate_cross_halls(pts, group):
            steps = hx.shape[0]
            for i in range(steps):
                for c in range(4):
                    verts.append((hx[i, c], hy[i, c], hz[i, c]))
            for i in range(steps - 1):
                for c in range(4):
                    c_next = (c + 1) % 4
                    a = v_offset + i * 4 + c
                    b = v_offset + i * 4 + c_next
                    d = v_offset + (i + 1) * 4 + c_next
                    e = v_offset + (i + 1) * 4 + c
                    faces.append((a, b, d, e))
            v_offset += steps * 4
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"# Knot Souls procedural level (seed={r['seed']}, b1={r['b1']}, portals={len(portals)})\n")
        for vx, vy, vz in verts:
            f.write(f"v {vx:.6f} {vy:.6f} {vz:.6f}\n")
        for fa, fb, fc, fd in faces:
            f.write(f"f {fa} {fb} {fc} {fd}\n")
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Knot Souls procedural level generator")
    ap.add_argument("--seed", type=int, default=None, help="random seed (default: random)")
    ap.add_argument("--trials", type=int, default=0, help="run this many consecutive seeds and print a table")
    ap.add_argument("--no-plot", action="store_true", help="skip the 3D PDF figure")
    ap.add_argument("--no-show", action="store_true", help="save the PDF but do not open a window")
    ap.add_argument("--no-resolve-overlap", action="store_true", help="disable repulsive tube overlap resolution")
    ap.add_argument("--shortcut-mode", choices=["greedy", "budgeted"], default="greedy",
                    help="shortcut selection strategy (default: greedy)")
    ap.add_argument("--shortcut-budget", type=int, default=4, help="budget for budgeted shortcut mode")
    ap.add_argument("--out", default="discrete_architecture_hub.pdf", help="output PDF for the figure")
    ap.add_argument("--html", default=None, help="optional interactive 3D HTML output path")
    ap.add_argument("--obj", default=None, help="optional Wavefront .obj mesh output path")
    args = ap.parse_args()
    cfg = LevelConfig(
        resolve_overlap=not args.no_resolve_overlap,
        shortcut_mode=args.shortcut_mode,
        shortcut_budget=args.shortcut_budget,
    )
    seed = args.seed if args.seed is not None else random.randint(0, 1_000_000)
    print("--- DISCRETE LABYRINTH GENERATOR ---")
    if args.trials > 0:
        results_table(seed, args.trials, cfg=cfg)
    else:
        level = generate_level(seed, cfg=cfg)
        print_report(level)
        if not args.no_plot:
            plot_level(level, out=args.out, show=not args.no_show)
        if args.html:
            export_html(level, out=args.html)
        if args.obj:
            export_obj(level, out=args.obj)
