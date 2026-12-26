import unittest

import numpy as np

from scrollfill import repair, topology
from review import apply_choices, check, make_page


class TestScrollFill(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((39, 47, 53), np.uint8)
        self.x[16:19] = 1
        self.x[:, :3] = 2
        self.mask = np.zeros_like(self.x)
        self.mask[16:19, 19:22, 19:22] = 1
        self.x[self.mask != 0] = 0

    def test_auto(self):
        original = self.x.copy()
        out, d, events = repair(self.x)
        np.testing.assert_array_equal(self.x, original)
        np.testing.assert_array_equal(d, self.mask)
        self.assertEqual(topology(self.x == 1), (1, 1, 0))
        self.assertEqual(topology(out == 1), (1, 0, 0))
        self.assertTrue((out[original == 2] == 2).all())
        self.assertEqual(sum(e["reason"] == "suggest_fill" for e in events), 1)
        self.assertFalse(repair(out)[1].any())

    def test_axis_permutations(self):
        for perm in [(2, 0, 1), (1, 2, 0)]:
            x = self.x.transpose(perm)[::-1]
            m = self.mask.transpose(perm)[::-1]
            np.testing.assert_array_equal(repair(x, m)[1], m)

    def test_disconnected_sheets(self):
        x = self.x.copy()
        x[23:26] = 1
        m = np.zeros_like(x)
        m[19:23, 25:27, 25:27] = 1
        self.assertFalse(repair(x, m)[1].any())

    def test_already_joined_sheets(self):
        x = np.zeros_like(self.x)
        x[14:17] = x[20:23] = 1
        x[17:20, 16:24, 14:17] = x[17:20, 16:24, 24:27] = 1
        m = np.zeros_like(x)
        m[17:20, 16:24, 17:24] = 1
        self.assertGreater(topology(x==1)[1], topology((x | m)==1)[1])
        self.assertFalse(repair(x, m)[1].any())

    def test_validation(self):
        for bad in [self.x[0], self.x.astype(float), self.x + 5, np.array([])]:
            with self.assertRaises(ValueError):
                repair(bad)
        for m in [self.x == 2, self.x == 1, self.x[0] == 0]:
            with self.assertRaises(ValueError):
                repair(self.x, m)

    def test_review(self):
        x = self.x
        m = self.mask
        sha = check(x, m)
        np.testing.assert_array_equal(apply_choices(x, m, dict(id=sha, accept=[])), x)
        np.testing.assert_array_equal(apply_choices(x, m, dict(id=sha, accept=[0])), x | m)
        for bad in [dict(id="stale", accept=[0]), dict(id=sha, accept=[-1]), dict(id=sha, accept=[True])]:
            with self.assertRaises(ValueError):
                apply_choices(x, m, bad)
        page = make_page(x, m, np.full_like(x, 80))
        self.assertIn(sha, page)
        self.assertNotIn("/*PAYLOAD*/", page)


if __name__ == "__main__":
    unittest.main()
