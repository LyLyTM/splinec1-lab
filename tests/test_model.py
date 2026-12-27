import unittest
from fractions import Fraction

from splinec1.model import (
    analyze, boundary_vertices, clough_tocher, constraint_rows,
    constraint_singular_values, convex_polygon, cross, degree_dimension,
    evaluate, fan, fan_dirs, grid, left_dependencies, nested_inverted,
    nested_triangles, polygon_triangulations, powell_sabin, pt,
    spline_basis, strang_formula, strip, subspace_dim, triangular_lattice,
    validate, vertex_lines,
)

F = Fraction


class TestDimension(unittest.TestCase):
    def test_single_triangle(self):
        a = analyze([pt(0, 0), pt(1, 0), pt(0, 1)], [(0, 1, 2)])
        self.assertEqual((a["dim"], a["LB"], a["excess"]), (10, 10, 0))

    def test_square_diagonal(self):
        a = analyze(*grid(1))
        self.assertEqual((a["dim"], a["LB"]), (13, 13))

    def test_fan_formula(self):
        for n in range(3, 10):
            a = analyze(*fan(n))
            self.assertEqual(a["dim"], 3 * n + 3)
            self.assertEqual(a["excess"], 0)

    def test_grid_same_diagonal_no_singular(self):
        for m in range(1, 5):
            a = analyze(*grid(m))
            self.assertEqual(a["sigma"], 0)
            self.assertEqual(a["dim"], a["LB"])

    def test_grid_alternating_singular_count(self):
        # m=3 alternating diagonals: 2 singular interior vertices
        mask = sum(1 << k for k in range(9) if (k // 3 + k % 3) % 2)
        a = analyze(*grid(3, mask))
        self.assertEqual((a["sigma"], a["dim"], a["LB"]), (2, 47, 47))

    def test_cross_singular_jump(self):
        a = analyze(*cross())
        self.assertEqual((a["sigma"], a["dim"], a["LB"]), (1, 16, 16))
        for t in (F(1, 100), F(-1, 10), F(1, 2)):
            b = analyze(*cross(pt(1 + t, 1)))
            self.assertEqual((b["sigma"], b["dim"], b["LB"]), (0, 15, 15))

    def test_deficiency_is_sigma_plus_excess(self):
        cases = [grid(2), grid(3), cross(), fan(6), triangular_lattice(4),
                 nested_triangles(), nested_inverted(), strip(6),
                 clough_tocher(*grid(2)), powell_sabin(*grid(2))]
        for pts, tris in cases:
            a = analyze(pts, tris)
            self.assertEqual(a["deficiency"], a["sigma"] + a["excess"])
            self.assertGreaterEqual(a["excess"], 0)

    def test_polygon_census_small(self):
        for n, total in [(5, 5), (6, 14), (7, 42)]:
            pts = convex_polygon(n)
            count = 0
            for tris in polygon_triangulations(n):
                a = analyze(pts, tris)
                self.assertEqual(a["dim"], 3 * n + 1)
                count += 1
            self.assertEqual(count, total)

    def test_grid3_diagonal_census(self):
        from collections import Counter
        cnt = Counter()
        for mask in range(512):
            a = analyze(*grid(3, mask))
            cnt[(a["sigma"], a["excess"])] += 1
        self.assertEqual(cnt, Counter({(0, 0): 392, (1, 0): 112, (2, 0): 8}))

    def test_triangular_lattice(self):
        for m in range(1, 6):
            a = analyze(*triangular_lattice(m))
            self.assertEqual(a["excess"], 0)
            self.assertEqual(a["sigma"], 0)

    def test_nested(self):
        for s in (F(1, 4), F(1, 3), F(1, 2)):
            self.assertEqual(analyze(*nested_triangles(s))["dim"], 16)
        self.assertEqual(analyze(*nested_inverted(F(1, 3)))["dim"], 16)
        with self.assertRaises(ValueError):
            analyze(*nested_inverted(F(1, 2)))  # degenerate

    def test_refinements(self):
        single = ([pt(0, 0), pt(3, 0), pt(0, 3)], [(0, 1, 2)])
        self.assertEqual(analyze(*clough_tocher(*single))["dim"], 12)
        self.assertEqual(analyze(*powell_sabin(*single))["dim"], 21)
        a = analyze(*powell_sabin(*grid(2)))
        self.assertEqual((a["sigma"], a["dim"], a["LB"]), (8, 91, 91))

    def test_quasi_singular_fan(self):
        pts, tris = fan_dirs([(2, 0), (0, 2), (-2, 0), (0, -2), (2, -1)])
        self.assertEqual(len(vertex_lines(pts, tris, 0)), 3)
        a = analyze(pts, tris)
        self.assertEqual((a["sigma"], a["excess"], a["dim"]), (0, 0, 18))


class TestDegree(unittest.TestCase):
    def test_degree_formula_cases(self):
        cases = [grid(1), cross(), cross(pt(F(5, 4), 1)), fan(5),
                 nested_triangles()]
        for pts, tris in cases:
            for d in range(2, 6):
                self.assertEqual(degree_dimension(pts, tris, d),
                                 strang_formula(pts, tris, d))

    def test_degree_one_is_vertex_values(self):
        pts, tris = grid(2)
        self.assertEqual(degree_dimension(pts, tris, 1), len(pts))


class TestBasisAndSubspaces(unittest.TestCase):
    def test_basis_dimension_and_constraints(self):
        pts, tris = grid(2)
        basis = spline_basis(pts, tris)
        self.assertEqual(len(basis), analyze(pts, tris)["dim"])
        rows = constraint_rows(pts, tris)
        for vec in basis:
            for row in rows:
                self.assertEqual(
                    sum(c * vec[i] for i, c in row.items()), 0)

    def test_global_cubic_reproduced(self):
        # p(x, y) = 1 + 2x - y + x^2 + 3xy - y^3 is a spline on any mesh
        def p(x, y):
            return 1 + 2 * x - y + x * x + 3 * x * y - y ** 3
        def px(x, y):
            return 2 + 2 * x + 3 * y
        def py(x, y):
            return -1 + 3 * x - 3 * y * y
        pts, tris = grid(2)
        vec = [F(0)] * (3 * len(pts) + len(tris))
        for v, (x, y) in enumerate(pts):
            vec[3 * v:3 * v + 3] = [p(x, y), px(x, y), py(x, y)]
        for ti, t in enumerate(tris):
            cen = tuple(sum(pts[v][d] for v in t) / 3 for d in range(2))
            vec[3 * len(pts) + ti] = p(*cen)
        for row in constraint_rows(pts, tris):
            self.assertEqual(sum(c * vec[i] for i, c in row.items()), 0)
        for ti, t in enumerate(tris):
            cen = tuple(sum(pts[v][d] for v in t) / 3 for d in range(2))
            self.assertEqual(evaluate(pts, tris, vec, ti, cen), p(*cen))

    def test_vertex_value_map_surjective(self):
        for pts, tris in [grid(2), grid(3), cross(), fan(5),
                          nested_triangles(), triangular_lattice(3)]:
            a = analyze(pts, tris)
            kernel = subspace_dim(pts, tris, [3 * v for v in range(len(pts))])
            self.assertEqual(a["dim"] - kernel, len(pts))

    def test_bubble_only(self):
        # jets all zero: at most a 1-dimensional space in these cases
        for (pts, tris), expected in [(grid(2), 1), (fan(5), 0),
                                      (cross(), 1),
                                      (clough_tocher(*grid(2)), 0)]:
            V = len(pts)
            got = subspace_dim(pts, tris,
                               [3 * v + k for v in range(V) for k in range(3)])
            self.assertEqual(got, expected)

    def test_boundary_clamped(self):
        pts, tris = grid(3)
        bnd = boundary_vertices(tris)
        got = subspace_dim(pts, tris,
                           [3 * v + k for v in bnd for k in range(3)])
        self.assertEqual(got, 9)


class TestDependencies(unittest.TestCase):
    def test_singular_dependency_support_four(self):
        for pts, tris in [cross(),
                          grid(3, sum(1 << k for k in range(9)
                                      if (k // 3 + k % 3) % 2))]:
            deps = left_dependencies(pts, tris)
            self.assertEqual(len(deps), analyze(pts, tris)["sigma"])
            for dep in deps:
                self.assertEqual(sum(1 for v in dep if v), 4)

    def test_no_dependency_generic(self):
        self.assertEqual(left_dependencies(*grid(3)), [])

    def test_singular_value_vanishes_linearly(self):
        s1 = constraint_singular_values(*cross(pt(1 + F(1, 10), 1)))[0]
        s2 = constraint_singular_values(*cross(pt(1 + F(1, 100), 1)))[0]
        self.assertGreater(s1, 5 * s2)
        self.assertLess(s1, 15 * s2)
        s0 = constraint_singular_values(*cross())[0]
        self.assertLess(s0, 1e-8)

    def test_validate_rejects_degenerate(self):
        with self.assertRaises(ValueError):
            validate([pt(0, 0), pt(1, 0), pt(2, 0)], [(0, 1, 2)])


if __name__ == "__main__":
    unittest.main()
