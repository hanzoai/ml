"""Reference routing and scatter semantics for grouped expert kernel tests."""
import math
import unittest


def route(scores, k):
    if not 1 <= k <= len(scores) or not all(math.isfinite(x) for x in scores):
        raise ValueError("invalid router scores")
    ids = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
    m = scores[ids[0]]
    w = [math.exp(scores[i]-m) for i in ids]
    total = math.fsum(w)
    return list(zip(ids, (v/total for v in w)))


def combine(routes, expert_outputs):
    if not routes:
        raise ValueError("no routed experts")
    width = len(expert_outputs[routes[0][0]])
    if any(len(expert_outputs[i]) != width for i, _ in routes):
        raise ValueError("expert width mismatch")
    return [math.fsum(w * expert_outputs[i][j] for i, w in routes)
            for j in range(width)]


class MoETests(unittest.TestCase):
    def test_ties(self):
        self.assertEqual([i for i, _ in route([1.0]*256, 8)], list(range(8)))

    def test_weighted_sum(self):
        self.assertEqual(combine(route([0, 0], 2), [[2, 4], [4, 8]]), [3, 6])

    def test_extremes(self):
        self.assertEqual(route([10000, -10000], 2), [(0, 1.0), (1, 0.0)])


if __name__ == "__main__":
    unittest.main()
