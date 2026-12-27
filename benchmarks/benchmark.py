"""Exact benchmark tables for the C^1 cubic spline dimension lab.

Run: python3 benchmarks/benchmark.py
All dimensions are exact rational computations; only Table 5's
singular values are floating point (diagnostic).
"""

import random
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from splinec1.model import (  # noqa: E402
    analyze, boundary_vertices, clough_tocher, constraint_singular_values,
    convex_polygon, cross, degree_dimension, fan, fan_dirs, grid,
    left_dependencies, nested_inverted, nested_triangles,
    polygon_triangulations, powell_sabin, pt, strang_formula, strip,
    subspace_dim, triangular_lattice,
)

F = Fraction


def show(name, pts, tris):
    a = analyze(pts, tris)
    print(f"  {name:<28} F={a['F']:>3} VB={a['VB']:>3} VI={a['VI']:>3} "
          f"sigma={a['sigma']} LB={a['LB']:>3} dim={a['dim']:>3} "
          f"excess={a['excess']}")
    return a


def main():
    t0 = time.time()

    print("Table 1: basic triangulations (dim vs Schumaker LB)")
    show("single triangle", [pt(0, 0), pt(1, 0), pt(0, 1)], [(0, 1, 2)])
    show("square, one diagonal", *grid(1))
    show("fan n=5", *fan(5))
    show("cross (singular centre)", *cross())
    show("cross (centre moved)", *cross(pt(F(5, 4), 1)))
    show("quasi-singular fan", *fan_dirs([(2, 0), (0, 2), (-2, 0),
                                          (0, -2), (2, -1)]))
    show("nested triangles", *nested_triangles())
    show("nested inverted", *nested_inverted())
    show("strip n=8", *strip(8))

    print("Table 2: growth families")
    for n in range(3, 11):
        show(f"fan n={n}", *fan(n))
    for m in range(1, 6):
        show(f"grid {m}x{m} same diag", *grid(m))
        mask = sum(1 << k for k in range(m * m) if (k // m + k % m) % 2)
        show(f"grid {m}x{m} alternating", *grid(m, mask))
    for m in range(1, 7):
        show(f"triangular lattice m={m}", *triangular_lattice(m))

    print("Table 3: census of convex polygon triangulations")
    for n in range(3, 10):
        pts = convex_polygon(n)
        cnt = Counter()
        for tris in polygon_triangulations(n):
            a = analyze(pts, tris)
            cnt[(a["dim"], a["excess"])] += 1
        print(f"  n={n}: {sum(cnt.values())} triangulations, "
              f"(dim, excess) counts {dict(cnt)}")

    print("Table 4: grid diagonal census / sampling")
    cnt = Counter()
    for mask in range(512):
        a = analyze(*grid(3, mask))
        cnt[(a["sigma"], a["excess"], a["dim"])] += 1
    print(f"  grid 3x3 all 512 diagonal choices: {sorted(cnt.items())}")
    rng = random.Random(7)
    cnt = Counter()
    for _ in range(200):
        a = analyze(*grid(4, rng.randrange(65536)))
        cnt[(a["sigma"], a["excess"])] += 1
    print(f"  grid 4x4, 200 sampled masks (seed 7): {sorted(cnt.items())}")

    print("Table 5: singular vertex -- dimension jump and conditioning")
    for t in [F(-1, 2), F(-1, 10), F(-1, 100), F(0), F(1, 100),
              F(1, 10), F(1, 2)]:
        pts, tris = cross(pt(1 + t, 1))
        a = analyze(pts, tris)
        smin = constraint_singular_values(pts, tris)[0]
        print(f"  centre offset t={str(t):>6}: sigma={a['sigma']} "
              f"dim={a['dim']} LB={a['LB']} sigma_min={smin:.6f}")

    print("Table 6: degree d = 1..6 vs Strang/Schumaker formula")
    cases = {"square": grid(1), "cross": cross(),
             "cross-perturbed": cross(pt(F(5, 4), 1)), "fan5": fan(5),
             "grid2": grid(2), "nested": nested_triangles()}
    for name, (pts, tris) in cases.items():
        cells = []
        for d in range(1, 7):
            dim = degree_dimension(pts, tris, d)
            cells.append(f"d{d}:{dim}/{strang_formula(pts, tris, d)}")
        print(f"  {name:<16} " + "  ".join(cells))

    print("Table 7: Clough-Tocher / Powell-Sabin refinement")
    single = ([pt(0, 0), pt(3, 0), pt(0, 3)], [(0, 1, 2)])
    show("CT single", *clough_tocher(*single))
    show("PS single", *powell_sabin(*single))
    show("CT grid2", *clough_tocher(*grid(2)))
    show("PS grid2", *powell_sabin(*grid(2)))
    show("CT grid3", *clough_tocher(*grid(3)))
    show("PS grid3", *powell_sabin(*grid(3)))

    print("Table 8: interpolation maps and subspaces")
    cases = {"single": single, "square": grid(1), "cross": cross(),
             "fan5": fan(5), "grid2": grid(2), "grid3": grid(3),
             "trilat3": triangular_lattice(3), "nested": nested_triangles(),
             "PS-single": powell_sabin(*single),
             "CT-grid2": clough_tocher(*grid(2))}
    for name, (pts, tris) in cases.items():
        a = analyze(pts, tris)
        V = len(pts)
        val_kernel = subspace_dim(pts, tris, [3 * v for v in range(V)])
        bubble_only = subspace_dim(
            pts, tris, [3 * v + k for v in range(V) for k in range(3)])
        bnd = boundary_vertices(tris)
        clamped = subspace_dim(
            pts, tris, [3 * v + k for v in bnd for k in range(3)])
        print(f"  {name:<10} dim={a['dim']:>3} V={V:>3} "
              f"value-map rank={a['dim'] - val_kernel:>3} "
              f"bubble-only={bubble_only} boundary-clamped={clamped}")

    print("Table 9: random rational perturbations (seeded)")
    rng = random.Random(11)
    cnt = Counter()
    for _ in range(60):
        pert = {(x, y): (F(rng.randint(-3, 3), 10),
                         F(rng.randint(-3, 3), 10))
                for x in (1, 2) for y in (1, 2)}
        a = analyze(*grid(3, rng.randrange(512), pert))
        cnt[(a["sigma"], a["excess"])] += 1
    print(f"  grid 3x3 perturbed interior, 60 trials: {sorted(cnt.items())}")
    cnt = Counter()
    skipped = 0
    for _ in range(100):
        pert = {(x, y): (F(rng.randint(-2, 2), 10),
                         F(rng.randint(-2, 2), 10))
                for x in range(1, 4) for y in range(1, 4)}
        try:
            a = analyze(*grid(4, rng.randrange(65536), pert))
        except ValueError:
            skipped += 1  # perturbation made a triangle degenerate
            continue
        cnt[(a["sigma"], a["excess"])] += 1
    print(f"  grid 4x4 perturbed interior, 100 trials "
          f"({skipped} degenerate skipped): {sorted(cnt.items())}")

    print("Table 10: constraint dependencies (left nullspace)")
    for name, (pts, tris) in {
            "cross": cross(),
            "grid3 alternating": grid(
                3, sum(1 << k for k in range(9) if (k // 3 + k % 3) % 2)),
            "grid4 alternating": grid(
                4, sum(1 << k for k in range(16) if (k // 4 + k % 4) % 2)),
            "PS grid2": powell_sabin(*grid(2)),
            "grid3 same diagonal": grid(3)}.items():
        a = analyze(pts, tris)
        deps = left_dependencies(pts, tris)
        supports = [sum(1 for v in dep if v) for dep in deps]
        print(f"  {name:<20} EI={a['EI']:>3} sigma={a['sigma']} "
              f"deficiency={a['deficiency']} dependency supports={supports}")

    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
