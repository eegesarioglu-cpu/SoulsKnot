import os
import tempfile
import unittest
import numpy as np
from Souls_Topology import (
    LevelConfig,
    alexander_polynomial,
    compute_bishop_frame,
    export_html,
    export_obj,
    generate_complex_labyrinth_knot,
    generate_level,
    seam_mismatch,
    wrap_pi,
    writhe,
)
class TestSoulsTopology(unittest.TestCase):
    def test_holonomy_and_closed_frame_seam(self):
        pts = generate_complex_labyrinth_knot(num_points=600, complexity=4, seed=7)
        T_raw, U_raw, _, theta = compute_bishop_frame(pts, close_frame=False)
        T_cl, U_cl, _, _ = compute_bishop_frame(pts, close_frame=True)
        wr = writhe(pts)
        self.assertLess(abs(wrap_pi(theta - 2 * np.pi * wr)), 1e-6)
        self.assertGreater(seam_mismatch(T_raw, U_raw), 1e-2)
        self.assertLess(seam_mismatch(T_cl, U_cl), 1e-2)
    def test_alexander_polynomial_known_knots(self):
        t = np.linspace(0, 2 * np.pi, 300, endpoint=False)
        circle = np.column_stack([np.cos(t), np.sin(t), np.zeros_like(t)])
        self.assertEqual(alexander_polynomial(circle)[0], [1])
        trefoil = np.column_stack([
            np.sin(t) + 2 * np.sin(2 * t),
            np.cos(t) - 2 * np.cos(2 * t),
            -np.sin(3 * t),
        ])
        self.assertEqual(alexander_polynomial(trefoil)[0], [1, -1, 1])
        fig8 = np.column_stack([
            (2 + np.cos(2 * t)) * np.cos(3 * t),
            (2 + np.cos(2 * t)) * np.sin(3 * t),
            np.sin(4 * t),
        ])
        self.assertEqual(alexander_polynomial(fig8)[0], [1, -3, 1])
    def test_topological_invariants_and_overlap_resolution(self):
        for seed in (1, 2, 3):
            r = generate_level(seed)
            self.assertEqual(r["C"], 1)
            self.assertEqual(r["b1"], 1 + r["m"])
            self.assertGreaterEqual(r["mindeg"], 2)
            self.assertLessEqual(r["d_spokes"], r["bound"] + 1e-9)
            self.assertEqual(r["overlap"], 0.0)
            self.assertNotEqual(r["start"], r["hub"])
            self.assertGreaterEqual(len(r["alexander"]), 1)
    def test_budgeted_shortcuts_respect_budget(self):
        cfg = LevelConfig(shortcut_mode="budgeted", shortcut_budget=3)
        r = generate_level(1, cfg=cfg)
        total_shortcuts = len(r["standard"]) + len(r["oneway"])
        self.assertLessEqual(total_shortcuts, 3)
    def test_exports_html_and_obj_with_portals(self):
        r = generate_level(1)
        with tempfile.TemporaryDirectory() as tmp:
            html_path = os.path.join(tmp, "test.html")
            obj_portals = os.path.join(tmp, "portals.obj")
            obj_solid = os.path.join(tmp, "solid.obj")
            export_html(r, out=html_path)
            export_obj(r, out=obj_portals, open_portals=True)
            export_obj(r, out=obj_solid, open_portals=False)
            self.assertTrue(os.path.exists(html_path) and os.path.getsize(html_path) > 1000)
            with open(obj_portals) as fp:
                faces_portals = sum(1 for line in fp if line.startswith("f "))
            with open(obj_solid) as fs:
                faces_solid = sum(1 for line in fs if line.startswith("f "))
            self.assertLess(faces_portals, faces_solid)
if __name__ == "__main__":
    unittest.main()
