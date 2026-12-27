"""Exact dimension laboratory for C^1 cubic splines S^1_3 on triangulations.

Model
-----
A cubic polynomial on one triangle is parametrised by the 9 jet data
(value and gradient at the three vertices) plus the value at the
centroid (the "bubble" coordinate): 10 data for the 10-dimensional
space P_3.  Across an interior edge AB shared by two triangles, the
restrictions to AB are cubics determined by the endpoint jets, so C^0
continuity and the tangential derivative match automatically once the
jets at A and B are shared variables.  The normal derivative along AB
is a quadratic determined by its endpoint values (again shared jets)
and its midpoint value.  Hence C^1 continuity across AB is exactly
ONE linear equation: the two midpoint normal derivatives agree.

So with V vertices and F triangles the spline space is the nullspace
of an E_I x (3V + F) exact rational matrix (E_I = interior edges),
and

    dim S^1_3 = 3V + F - rank.

Schumaker's lower bound (simply connected polygonal domain) is

    LB = 3 V_B + 2 V_I + 1 + sigma,

where V_B / V_I are boundary / interior vertices and sigma counts
singular interior vertices (incident edges lie on exactly two lines).
Euler's relations give 3V + F - E_I = LB - sigma, so the rank
deficiency of the constraint matrix is exactly sigma + excess, where
excess = dim - LB >= 0 is the quantity the motivating paper shows can
be positive.  Everything here is computed in exact rational arithmetic
(Fraction); no floating point enters any dimension claim.
"""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from math import comb, gcd

MONO3 = [(i, d - i) for d in range(4) for i in range(d + 1)]  # 10 monomials


def pt(x, y):
    return (Fraction(x), Fraction(y))


# ---------------------------------------------------------------- linear algebra

def sparse_rank(rows, ncols):
    """Rank of a sparse matrix given as a list of dicts {col: Fraction}."""
    rows = [dict(r) for r in rows if r]
    rank = 0
    used = [False] * len(rows)
    # column -> row indices, rebuilt lazily by scanning; matrices are small
    for _ in range(min(len(rows), ncols)):
        # pick the sparsest remaining row and its first column as pivot
        best = None
        for i, r in enumerate(rows):
            if not used[i] and r and (best is None or len(r) < len(rows[best])):
                best = i
        if best is None:
            break
        piv_row = rows[best]
        col = min(piv_row, key=lambda c: sum(1 for i, r in enumerate(rows)
                                             if not used[i] and c in r))
        pv = piv_row[col]
        if pv != 1:
            piv_row = {c: v / pv for c, v in piv_row.items()}
            rows[best] = piv_row
        used[best] = True
        rank += 1
        for i, r in enumerate(rows):
            if used[i] or col not in r:
                continue
            f = r[col]
            new = dict(r)
            for c, v in piv_row.items():
                nv = new.get(c, Fraction(0)) - f * v
                if nv:
                    new[c] = nv
                elif c in new:
                    del new[c]
            rows[i] = new
    return rank


def dense_rank(rows):
    """Rank of a dense Fraction matrix (small cases / cross-checks)."""
    m = [list(r) for r in rows]
    if not m:
        return 0
    ncols = len(m[0])
    rank = 0
    for c in range(ncols):
        piv = next((r for r in range(rank, len(m)) if m[r][c]), None)
        if piv is None:
            continue
        m[rank], m[piv] = m[piv], m[rank]
        pv = m[rank][c]
        m[rank] = [v / pv for v in m[rank]]
        for r in range(len(m)):
            if r != rank and m[r][c]:
                f = m[r][c]
                m[r] = [a - f * b for a, b in zip(m[r], m[rank])]
        rank += 1
        if rank == len(m):
            break
    return rank


def nullspace(rows, ncols):
    """Exact nullspace basis (dense Fraction vectors) of sparse dict rows."""
    m = [[r.get(c, Fraction(0)) for c in range(ncols)] for r in rows]
    pivots = []
    rank = 0
    for c in range(ncols):
        piv = next((r for r in range(rank, len(m)) if m[r][c]), None)
        if piv is None:
            continue
        m[rank], m[piv] = m[piv], m[rank]
        pv = m[rank][c]
        m[rank] = [v / pv for v in m[rank]]
        for r in range(len(m)):
            if r != rank and m[r][c]:
                f = m[r][c]
                m[r] = [a - f * b for a, b in zip(m[r], m[rank])]
        pivots.append(c)
        rank += 1
        if rank == len(m):
            break
    free = [c for c in range(ncols) if c not in pivots]
    basis = []
    for f in free:
        vec = [Fraction(0)] * ncols
        vec[f] = Fraction(1)
        for r, c in enumerate(pivots):
            vec[c] = -m[r][f]
        basis.append(vec)
    return basis


# ---------------------------------------------------------------- triangulation

def edge_map(tris):
    em = defaultdict(list)
    for ti, t in enumerate(tris):
        for a, b in combinations(t, 2):
            em[tuple(sorted((a, b)))].append(ti)
    return em


def validate(pts, tris):
    """Check nondegenerate triangles and a manifold edge structure."""
    for t in tris:
        a, b, c = (pts[v] for v in t)
        area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if area2 == 0:
            raise ValueError(f"degenerate triangle {t}")
    for e, ts in edge_map(tris).items():
        if len(ts) > 2:
            raise ValueError(f"edge {e} in {len(ts)} triangles")
    return True


def boundary_vertices(tris):
    out = set()
    for e, ts in edge_map(tris).items():
        if len(ts) == 1:
            out.update(e)
    return out


def _line_direction(dx, dy):
    den = dx.denominator * dy.denominator // gcd(dx.denominator, dy.denominator)
    ix, iy = int(dx * den), int(dy * den)
    g = gcd(abs(ix), abs(iy)) or 1
    ix, iy = ix // g, iy // g
    if ix < 0 or (ix == 0 and iy < 0):
        ix, iy = -ix, -iy
    return (ix, iy)


def vertex_lines(pts, tris, v):
    """Set of lines through v carrying an incident edge."""
    dirs = set()
    for a, b in edge_map(tris):
        if v in (a, b):
            o = b if a == v else a
            dirs.add(_line_direction(pts[o][0] - pts[v][0],
                                     pts[o][1] - pts[v][1]))
    return dirs


def singular_vertices(pts, tris):
    bnd = boundary_vertices(tris)
    return [v for v in range(len(pts))
            if v not in bnd and len(vertex_lines(pts, tris, v)) == 2]


# ---------------------------------------------------------------- constraint matrix

def _jet_row(p, kind, mono=MONO3):
    x, y = p
    row = []
    for i, j in mono:
        if kind == 0:
            row.append(x ** i * y ** j)
        elif kind == 1:
            row.append(i * x ** (i - 1) * y ** j if i else Fraction(0))
        else:
            row.append(j * x ** i * y ** (j - 1) if j else Fraction(0))
    return row


_basis_cache = {}


def triangle_basis(pts, tri):
    """Monomial coefficients (local coords, origin at tri[0]) of the 10
    basis cubics dual to (jets at vertices, centroid value)."""
    a = pts[tri[0]]
    rel = tuple((pts[v][0] - a[0], pts[v][1] - a[1]) for v in tri)
    if rel in _basis_cache:
        return _basis_cache[rel]
    rows = []
    for p in rel:
        for k in range(3):
            rows.append(_jet_row(p, k))
    cen = (sum(p[0] for p in rel) / 3, sum(p[1] for p in rel) / 3)
    rows.append(_jet_row(cen, 0))
    # solve rows * coeff = e_j for each j
    n = 10
    aug = [rows[r][:] + [Fraction(int(r == c)) for c in range(n)]
           for r in range(n)]
    for c in range(n):
        piv = next(r for r in range(c, n) if aug[r][c])
        aug[c], aug[piv] = aug[piv], aug[c]
        pv = aug[c][c]
        aug[c] = [v / pv for v in aug[c]]
        for r in range(n):
            if r != c and aug[r][c]:
                f = aug[r][c]
                aug[r] = [x - f * y for x, y in zip(aug[r], aug[c])]
    basis = [[aug[r][n + c] for r in range(n)] for c in range(n)]
    _basis_cache[rel] = basis
    return basis


def constraint_rows(pts, tris):
    """One sparse row per interior edge: midpoint normal derivatives agree.

    Variables: 3V jet variables (value, dx, dy per vertex) then F bubble
    variables (centroid values)."""
    validate(pts, tris)
    V, F = len(pts), len(tris)
    bases = [triangle_basis(pts, t) for t in tris]
    rows = []
    for (a, b), ts in sorted(edge_map(tris).items()):
        if len(ts) != 2:
            continue
        A, B = pts[a], pts[b]
        nx, ny = -(B[1] - A[1]), (B[0] - A[0])  # normal (unnormalised)
        row = defaultdict(Fraction)
        for s, ti in zip((1, -1), ts):
            tri = tris[ti]
            origin = pts[tri[0]]
            mid = ((A[0] + B[0]) / 2 - origin[0],
                   (A[1] + B[1]) / 2 - origin[1])
            grow = [nx * u + ny * v for u, v in
                    zip(_jet_row(mid, 1), _jet_row(mid, 2))]
            for lv in range(3):
                for k in range(3):
                    coef = sum(g * c for g, c in zip(grow, bases[ti][3 * lv + k]))
                    if coef:
                        row[3 * tri[lv] + k] += s * coef
            coef = sum(g * c for g, c in zip(grow, bases[ti][9]))
            if coef:
                row[3 * V + ti] += s * coef
        rows.append({c: v for c, v in row.items() if v})
    return rows


def analyze(pts, tris):
    """Dimension, Schumaker lower bound, excess, sigma, rank deficiency."""
    rows = constraint_rows(pts, tris)
    V, F = len(pts), len(tris)
    bnd = boundary_vertices(tris)
    VB, VI = len(bnd), V - len(bnd)
    sigma = len(singular_vertices(pts, tris))
    rk = sparse_rank(rows, 3 * V + F)
    dim = 3 * V + F - rk
    LB = 3 * VB + 2 * VI + 1 + sigma
    return {
        "V": V, "F": F, "VB": VB, "VI": VI, "EI": len(rows),
        "sigma": sigma, "LB": LB, "dim": dim, "excess": dim - LB,
        "rank": rk, "deficiency": len(rows) - rk,
    }


def spline_basis(pts, tris):
    """Exact basis of S^1_3 as vectors in (jets, bubbles) coordinates."""
    return nullspace(constraint_rows(pts, tris), 3 * len(pts) + len(tris))


def evaluate(pts, tris, vec, ti, p):
    """Value at point p (global coords) of the spline piece on triangle ti."""
    tri = tris[ti]
    origin = pts[tri[0]]
    local = (p[0] - origin[0], p[1] - origin[1])
    basis = triangle_basis(pts, tri)
    data = []
    for lv in range(3):
        data.extend(vec[3 * tri[lv] + k] for k in range(3))
    data.append(vec[3 * len(pts) + ti])
    mono = _jet_row(local, 0)
    return sum(data[j] * sum(m * c for m, c in zip(mono, basis[j]))
               for j in range(10))


def subspace_dim(pts, tris, zero_vars):
    """Dimension of splines whose listed variables vanish."""
    rows = constraint_rows(pts, tris)
    rows = rows + [{v: Fraction(1)} for v in zero_vars]
    return 3 * len(pts) + len(tris) - sparse_rank(rows, 3 * len(pts) + len(tris))


# ---------------------------------------------------------------- general degree

def degree_dimension(pts, tris, d):
    """dim S^1_d by the full constraint matrix (small cases only).

    Per interior edge: values at d+1 points and normal derivatives at
    d points of the edge (2d+1 equations)."""
    mono = [(i, dd - i) for dd in range(d + 1) for i in range(dd + 1)]
    ncoef = len(mono)
    F = len(tris)
    rows = []
    for (a, b), ts in sorted(edge_map(tris).items()):
        if len(ts) != 2:
            continue
        A, B = pts[a], pts[b]
        nx, ny = -(B[1] - A[1]), (B[0] - A[0])
        probes = []
        for i in range(d + 1):
            t = Fraction(i, d)
            probes.append(((A[0] + t * (B[0] - A[0]),
                            A[1] + t * (B[1] - A[1])), 0))
        if d >= 2:
            for i in range(d):
                t = Fraction(i, d - 1)
                probes.append(((A[0] + t * (B[0] - A[0]),
                                A[1] + t * (B[1] - A[1])), 1))
        for p, kind in probes:
            if kind == 0:
                grow = _jet_row(p, 0, mono)
            else:
                grow = [nx * u + ny * v for u, v in
                        zip(_jet_row(p, 1, mono), _jet_row(p, 2, mono))]
            row = [Fraction(0)] * (ncoef * F)
            for s, ti in zip((1, -1), ts):
                for c, v in enumerate(grow):
                    row[ncoef * ti + c] += s * v
            rows.append(row)
    return ncoef * F - dense_rank(rows)


def strang_formula(pts, tris, d):
    """binom(d+2,2) F - (2d+1) E_I + 3 V_I + sigma (sigma as for cubics)."""
    a = analyze(pts, tris)
    return comb(d + 2, 2) * a["F"] - (2 * d + 1) * a["EI"] + 3 * a["VI"] + a["sigma"]


# ---------------------------------------------------------------- families

def fan(n, center=pt(0, 0)):
    """Fan around one interior vertex; boundary on a rational circle."""
    pts = [center]
    for i in range(n):
        t = Fraction(i, 2) - Fraction(n, 4)
        pts.append(((1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)))
    tris = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]
    return pts, tris


def grid(m, diag_mask=None, perturb=None):
    """m x m squares, each split by a diagonal chosen by diag_mask bits
    (default: all main diagonals).  perturb: {(x, y): (dx, dy)}."""
    pts, idx = [], {}
    for y in range(m + 1):
        for x in range(m + 1):
            idx[(x, y)] = len(pts)
            pts.append(pt(x, y))
    if perturb:
        for (x, y), (dx, dy) in perturb.items():
            i = idx[(x, y)]
            pts[i] = (pts[i][0] + dx, pts[i][1] + dy)
    tris, k = [], 0
    for y in range(m):
        for x in range(m):
            a, b, c, dd = idx[(x, y)], idx[(x + 1, y)], idx[(x + 1, y + 1)], idx[(x, y + 1)]
            flip = diag_mask is not None and (diag_mask >> k) & 1
            tris += [(a, b, dd), (b, c, dd)] if flip else [(a, b, c), (a, c, dd)]
            k += 1
    return pts, tris


def convex_polygon(n):
    """Rational points on a circle (convex position)."""
    pts = []
    for i in range(n):
        t = Fraction(i, 2) - Fraction(n, 4)
        pts.append(((1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)))
    return pts


def polygon_triangulations(n):
    """All triangulations of a convex n-gon, as triangle index triples."""
    if n == 3:
        yield [(0, 1, 2)]
        return
    # fix edge (0, n-1); third vertex k splits into two sub-polygons
    for k in range(1, n - 1):
        left = list(range(0, k + 1))
        right = list(range(k, n))
        left_tris = [[]] if len(left) < 3 else \
            [[[left[i] for i in t] for t in tt]
             for tt in polygon_triangulations(len(left))]
        right_tris = [[]] if len(right) < 3 else \
            [[[right[i] for i in t] for t in tt]
             for tt in polygon_triangulations(len(right))]
        for lt in left_tris:
            for rt in right_tris:
                yield [(0, k, n - 1)] + lt + rt


def triangular_lattice(m):
    """Side-m triangular subdivision of a big triangle (affine image)."""
    pts, idx = [], {}
    for j in range(m + 1):
        for i in range(m + 1 - j):
            idx[(i, j)] = len(pts)
            pts.append((Fraction(i) + Fraction(j, 2), Fraction(j)))
    tris = []
    for j in range(m):
        for i in range(m - j):
            tris.append((idx[(i, j)], idx[(i + 1, j)], idx[(i, j + 1)]))
            if i + j < m - 1:
                tris.append((idx[(i + 1, j)], idx[(i + 1, j + 1)],
                             idx[(i, j + 1)]))
    return pts, tris


def cross(center=pt(1, 1)):
    """Square with a centre vertex: singular iff centre is the middle."""
    pts = [pt(0, 0), pt(2, 0), pt(2, 2), pt(0, 2), center]
    tris = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
    return pts, tris


def nested_triangles(scale=Fraction(1, 3), shift=pt(0, 0)):
    """Outer triangle, inner (same orientation) triangle, annulus split
    into 6 triangles plus the inner one: 7 triangles."""
    outer = [pt(0, 0), pt(6, 0), pt(0, 6)]
    cen = pt(2, 2)
    inner = [(cen[0] + scale * (p[0] - cen[0]) + shift[0],
              cen[1] + scale * (p[1] - cen[1]) + shift[1]) for p in outer]
    pts = outer + inner
    # quad between outer edge (i, i+1) and inner edge (3+i, 3+i+1)
    tris = [(3, 4, 5)]
    for i in range(3):
        o1, o2 = i, (i + 1) % 3
        i1, i2 = 3 + i, 3 + (i + 1) % 3
        tris += [(o1, o2, i2), (o1, i2, i1)]
    return pts, tris


def clough_tocher(pts, tris):
    """Split every triangle into 3 by its centroid."""
    pts = list(pts)
    out = []
    for t in tris:
        cen = tuple(sum(pts[v][d] for v in t) / 3 for d in range(2))
        ci = len(pts)
        pts.append(cen)
        for a, b in combinations(t, 2):
            out.append((a, b, ci))
    return pts, out


def powell_sabin(pts, tris):
    """Split every triangle into 6: centroid + edge midpoints."""
    pts = list(pts)
    mid = {}
    for a, b in edge_map(tris):
        mid[(a, b)] = len(pts)
        pts.append(((pts[a][0] + pts[b][0]) / 2,
                    (pts[a][1] + pts[b][1]) / 2))
    out = []
    for t in tris:
        cen = tuple(sum(pts[v][d] for v in t) / 3 for d in range(2))
        ci = len(pts)
        pts.append(cen)
        for v in t:
            others = [u for u in t if u != v]
            m1 = mid[tuple(sorted((v, others[0])))]
            m2 = mid[tuple(sorted((v, others[1])))]
            out += [(v, m1, ci), (v, ci, m2)]
    return pts, out


def fan_dirs(dirs):
    """Fan around the origin with boundary vertices in angular order."""
    pts = [pt(0, 0)] + [pt(x, y) for x, y in dirs]
    n = len(dirs)
    return pts, [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]


def strip(n):
    """Zigzag strip between two rows of n points (all boundary)."""
    pts = [pt(i, 0) for i in range(n)] + [pt(i, 1) for i in range(n)]
    tris = []
    for i in range(n - 1):
        tris += [(i, i + 1, n + i), (i + 1, n + i + 1, n + i)]
    return pts, tris


def nested_inverted(scale=Fraction(1, 3)):
    """Outer triangle with a reflected, scaled inner triangle (7 triangles).

    Degenerate at scale 1/2 (inner vertices hit outer edges)."""
    outer = [pt(0, 0), pt(6, 0), pt(3, 6)]
    cen = pt(3, 2)
    inner = [(cen[0] - scale * (p[0] - cen[0]),
              cen[1] - scale * (p[1] - cen[1])) for p in outer]
    pts = outer + inner
    tris = [(3, 4, 5), (0, 1, 5), (1, 4, 5), (1, 2, 4),
            (2, 3, 4), (2, 0, 3), (0, 5, 3)]
    return pts, tris


def left_dependencies(pts, tris):
    """Basis of {y : y^T A = 0} for the constraint matrix A.

    Its dimension is the rank deficiency sigma + excess; each basis
    vector is a dependency among the interior-edge equations."""
    rows = constraint_rows(pts, tris)
    n = 3 * len(pts) + len(tris)
    trows = []
    for c in range(n):
        r = {i: rows[i][c] for i in range(len(rows)) if c in rows[i]}
        if r:
            trows.append(r)
    return nullspace(trows, len(rows))


def constraint_singular_values(pts, tris):
    """Singular values (float, rows normalised) of the constraint matrix.

    Diagnostic only: dimension claims never use this.  Near a singular
    vertex the smallest singular value tends to 0 linearly, which is
    why floating-point rank decisions are unreliable there."""
    import math
    rows = constraint_rows(pts, tris)
    n = 3 * len(pts) + len(tris)
    A = []
    for r in rows:
        dense = [float(r.get(c, 0)) for c in range(n)]
        norm = math.sqrt(sum(v * v for v in dense)) or 1.0
        A.append([v / norm for v in dense])
    m = len(A)
    if m == 0:
        return []
    a = [[sum(A[i][k] * A[j][k] for k in range(n)) for j in range(m)]
         for i in range(m)]
    for _ in range(100):
        off = sum(a[i][j] ** 2 for i in range(m) for j in range(m) if i != j)
        if off < 1e-24:
            break
        for p in range(m):
            for q in range(p + 1, m):
                if abs(a[p][q]) < 1e-15:
                    continue
                theta = (0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p])
                          if a[p][p] != a[q][q] else math.pi / 4)
                c, s = math.cos(theta), math.sin(theta)
                for k in range(m):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(m):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
    return sorted(math.sqrt(max(a[i][i], 0.0)) for i in range(m))
