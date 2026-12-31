import unittest
import native_isa_moe_oracle as m

class GroupedMoETests(unittest.TestCase):
    def test_existing_oracle_suite(self):
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(m.MoETests)
        result = unittest.TestResult()
        suite.run(result)
        self.assertTrue(result.wasSuccessful(), (result.failures, result.errors))

    def test_invalid_routing(self):
        for scores, k in [([], 1), ([1], 0), ([float("nan")], 1)]:
            with self.subTest(scores=scores, k=k), self.assertRaises(ValueError):
                m.route(scores, k)

    def test_weight_normalization(self):
        r = m.route([3, 1, 2], 2)
        self.assertEqual([i for i, _ in r], [0, 2])
        self.assertAlmostEqual(sum(w for _, w in r), 1)
