import unittest

import numpy as np

from dexdemo.perception.semantic_association import associate_boxes


class AssociationTest(unittest.TestCase):
    def setUp(self):
        self.policy = dict(min_bbox_iou=.25, min_containment=.5, max_center_distance=.5)
        self.mask = np.zeros((12, 20), dtype=bool)
        self.mask[3:9, 4:12] = True
        self.box = [4, 3, 10, 9]

    def test_preserves_full_mask_and_computes_metrics(self):
        original = self.mask.copy()
        row = associate_boxes({"p": self.box}, {"m": self.mask}, self.policy)["p"]
        self.assertEqual((row["reason"], row["mask_id"]), ("matched", "m"))
        pair = row["candidates"]["m"]
        self.assertEqual(pair["bbox_iou"], .75)
        self.assertEqual(pair["containment"], .75)
        self.assertEqual(pair["outside_ratio"], .25)
        self.assertAlmostEqual(pair["center_distance"], 1 / np.sqrt(72))
        np.testing.assert_array_equal(self.mask, original)

    def test_remote_empty_and_absent_candidates(self):
        for masks in ({}, {"m": ~np.ones_like(self.mask)}, {"m": self.mask}):
            row = associate_boxes({"p": [15, 0, 20, 3]}, masks, self.policy)["p"]
            self.assertEqual((row["reason"], row["mask_id"]), ("no_match", None))

    def test_multiple_plausible_or_contested_candidates_abstain(self):
        other = self.mask.copy()
        other[3] = False
        row = associate_boxes({"p": self.box}, {"a": self.mask, "b": other}, self.policy)["p"]
        self.assertEqual((row["reason"], row["mask_id"]), ("ambiguous", None))
        rows = associate_boxes({"first": self.box, "second": self.box}, {"a": self.mask}, self.policy)
        self.assertTrue(all((r["reason"], r["mask_id"]) == ("contested", None) for r in rows.values()))

    def test_reject_invalid_inputs(self):
        for box, masks in (([-1, 3, 5, 7], {}), ([4, 3, 22, 9], {"a": self.mask}),
                           (self.box, {"a": self.mask.astype(float)}),
                           (self.box, {"a": self.mask, "b": self.mask[:10]})):
            with self.assertRaises(ValueError):
                associate_boxes({"p": box}, masks, self.policy)
