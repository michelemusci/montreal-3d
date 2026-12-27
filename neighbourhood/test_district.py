import json
import unittest

import numpy as np
import shapely as sh

from neighbourhood import district as d


class ModelTests(unittest.TestCase):
    def test_orientation(self):
        self.assertEqual(d.local(295377, 5044381), (77, 619))
        self.assertEqual(d.pixel(77, 619), (2125, 2411))

    def test_roof_keeps_courtyard(self):
        p = sh.box(295300, 5045000, 295311, 5045010).difference(
            sh.box(295302, 5045002, 295304, 5045005)
        )
        rings = d.loops(p)
        self.assertEqual(len(rings), 2)
        self.assertAlmostEqual(sh.Polygon(rings[0], rings[1:]).area, p.area, places=1)
        self.assertGreater(sh.Polygon(rings[0]).exterior.is_ccw, 0)

    def test_facade_detection(self):
        street = sh.STRtree([sh.box(0, 0, 30, 8)])
        self.assertAlmostEqual(d.setback((5, 11), (20, 11), street), 3, delta=0.02)
        self.assertEqual(d.setback((20, 11), (5, 11), street), -1)

    def test_a_road_before_the_sidewalk_ends_the_setback(self):
        # A wall 1 m from a roadway, with the sidewalk only on the far side of it.
        sidewalk = sh.STRtree([sh.box(0, 0, 30, 3)])
        road = sh.STRtree([sh.box(0, 3, 30, 10)])
        self.assertAlmostEqual(d.setback((5, 11), (20, 11), sidewalk, road), 1, delta=0.02)
        self.assertAlmostEqual(d.setback((5, 11), (20, 11), sidewalk), 8, delta=0.02)
        # A road with no sidewalk in sight makes no front.
        self.assertEqual(d.setback((5, 11), (20, 11), sh.STRtree([sh.box(0, 40, 1, 41)]), road), -1)

    def test_inputs(self):
        self.assertEqual(len(d.layer("roofs")), 4128)
        self.assertEqual(len(d.layer("trees")), 15011)
        self.assertEqual(len(d.layer("sidewalks")), 1726)

    def test_products(self):
        record = json.loads((d.OUT / "district.json").read_text())
        self.assertEqual(len(record["buildings"]), 4128)
        self.assertEqual(len({r["id"] for r in record["buildings"]}), 4128)
        self.assertEqual(len(record["trees"]), 15011)
        self.assertEqual(len(record["heights"]), 513 * 449)
        self.assertEqual(len(record["benches"]), 155)
        for r in record["buildings"]:
            self.assertTrue(1 <= r["h"] <= 120)
            self.assertGreaterEqual(len(r["rings"][0]), 3)
            self.assertEqual(len(r["rings"][0]), len(r["front"]))
            self.assertTrue(all(np.isfinite(r["center"])))

    def test_ground(self):
        from neighbourhood.ground import mask

        patch = mask([sh.box(d.E, d.N - 3, d.E + 3, d.N)])
        self.assertGreater(patch[d.H // 2 + 1, d.W // 2 + 1], 240)
        self.assertEqual(patch[d.H // 2 - 2, d.W // 2 - 2], 0)

    def test_no_unmapped_roof(self):
        r = json.loads((d.OUT / "district.json").read_text())
        self.assertEqual(r["stats"]["heights"], 4128)
        self.assertTrue(
            any("7473–7477 rue Drolet" in b["addresses"] for b in r["buildings"])
        )

    def test_mapped_addresses(self):
        r = json.loads((d.OUT / "district.json").read_text())
        self.assertGreater(sum("pitch" in b for b in r["buildings"]), 120)
        self.assertGreater(sum(len(b["faces"]) for b in r["buildings"]), 9000)
        for b in r["buildings"]:
            self.assertEqual(len(b["sites"]), len(b["addresses"]))
            for f in b["faces"]:
                self.assertTrue(0 <= f["setback"] <= 25)
                self.assertTrue(abs(f["a"][0]) < 2048 and abs(f["a"][1]) < 1792)

    def test_pavement(self):
        data = json.loads((d.OUT / "district.json").read_text())
        for key in ("road", "walk", "junction"):
            self.assertGreater(len(data[key]), 1000)
            self.assertTrue(all(len(r[0]) >= 3 for r in data[key]))

    def test_tree_grid(self):
        with d.rasterio.open(d.ROOT / "data/canopy.tif") as f:
            from rasterio.warp import transform

            coords = [(p.x, p.y) for p, *_ in d.layer("trees")[:100]]
            a, b = transform("EPSG:2950", f.crs, *zip(*coords))
            expected = np.array([s[0] for s in f.sample(zip(a, b))])
            np.testing.assert_allclose(d.canopy_at(coords), expected)

    def test_no_double_credit_for_extrapolation(self):
        data = json.loads((d.OUT / "district.json").read_text())
        proposed = [
            f for b in data["buildings"] for f in b["faces"] if f.get("projected")
        ]
        self.assertEqual(len(proposed), 401)
        for b in data["buildings"]:
            baseline = {f["address"] for f in b["faces"] if not f.get("projected")}
            self.assertFalse(
                any(f["address"] in baseline for f in b["faces"] if f.get("projected"))
            )
