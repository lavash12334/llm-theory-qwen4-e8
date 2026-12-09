"""CPU oracle for text-only QSA, before quantizing index keys or moving main KV.

See vLLM f41d5445e102d272b2ed0cc164c45c0e34132525, vllm/models/qwen4_exp/amd/
qsa_indexer.py and ops/qsa.py. This checks the math in float64, not the rounding
of the reference kernels' BF16/FP8 operands. No weights, GPU, or network needed.
"""

import json
import math
import unittest
from pathlib import Path


HEADS = 4
DIM = 128
ROTARY_DIM = 64  # Shared with main attention (256 * 0.25), not 128 * 0.25.
THETA = 10_000_000
EPS = 1e-6
GROUP = 4
BUDGET = 2048
MAX_BATCH = 4


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def norm_rope(raw, weights, position):
    inv_rms = 1 / math.sqrt(dot(raw, raw) / DIM + EPS)
    out = [x * inv_rms * (1 + w) for x, w in zip(raw, weights, strict=True)]
    # For text all three mRoPE position axes agree. The two halves pair.
    half = ROTARY_DIM // 2
    for i in range(half):
        angle = position / THETA ** (i / half)
        c, s = math.cos(angle), math.sin(angle)
        a, b = out[i], out[i + half]
        out[i], out[i + half] = a * c - b * s, b * c + a * s
    return out


def project(matrix, hidden, q_weights, position):
    qk = [dot(row, hidden) for row in matrix]
    assert len(qk) == (HEADS + 1) * DIM
    queries = [norm_rope(qk[h * DIM:(h + 1) * DIM], q_weights, position) for h in range(HEADS)]
    return queries, qk[HEADS * DIM:]  # Leave token K raw until the group closes.


def pool_key(raw, first_position, k_weights):
    assert len(raw) == GROUP
    mean = [math.fsum(column) / GROUP for column in zip(*raw, strict=True)]
    return norm_rope(mean, k_weights, first_position)


def score(queries, key):
    assert len(queries) == HEADS
    return math.fsum(max(0, dot(q, key)) for q in queries) / math.sqrt(DIM)


def selected_rows(scores, visible):
    complete = visible // GROUP
    assert 0 <= complete <= len(scores)
    # Tie and traversal conventions for this engine: older group wins an
    # exact tie, return logical rows in increasing order. vLLM top-k kernels
    # need not agree on tied indices or the order of the same selected set.
    groups = range(complete)
    if complete > BUDGET // GROUP:
        groups = sorted(sorted(groups, key=lambda g: (-scores[g], g))[:BUDGET // GROUP])
    return [g * GROUP + i for g in groups for i in range(GROUP)] + list(range(complete * GROUP, visible))


class CompressorFixture:
    """Exercise commit by watermark, including rejected raw and compact rows."""

    def __init__(self, weights):
        self.weights = weights
        self.ring = [None] * (GROUP - 1 + MAX_BATCH)
        self.keys = {}
        self.committed = self.end = 0

    def stage(self, rows):
        assert self.committed == self.end and 1 <= len(rows) <= MAX_BATCH
        start = self.end
        self.end += len(rows)
        # Write all verifier lanes first, as a batched projection would.
        for pos, raw in enumerate(rows, start):
            self.ring[pos % len(self.ring)] = (pos, raw)
        for pos in range(start, self.end):
            if (pos + 1) % GROUP == 0:
                first = pos + 1 - GROUP
                window = []
                for i in range(first, pos + 1):
                    tag, raw = self.ring[i % len(self.ring)]
                    assert tag == i, "tentative lane clobbered a still-open committed group"
                    window.append(raw)
                self.keys[first // GROUP] = pool_key(window, first, self.weights)

    def visible_keys(self, pos):
        assert 0 <= pos < self.end
        return [self.keys[g] for g in range((pos + 1) // GROUP)]

    def commit(self, count):
        assert 0 <= count <= self.end - self.committed
        self.committed += count
        self.end = self.committed  # Stale raw/group bytes must stay invisible.


def vector(*coords):
    values = [0.0] * DIM
    for i, value in coords:
        values[i] = value
    return values


class QsaReferenceTests(unittest.TestCase):
    def test_projection_split_norm_and_shared_partial_rope(self):
        config = json.loads(Path(__file__).with_name("config.json").read_bytes())["text_config"]
        self.assertEqual((config["indexer_n_heads"], config["indexer_kv_heads"], config["indexer_head_dim"]), (HEADS, 1, DIM))
        self.assertEqual((config["indexer_compress_ratio"], config["indexer_budget"], config["rms_norm_eps"]), (GROUP, BUDGET, EPS))
        self.assertEqual(config["head_dim"] * config["rope_parameters"]["partial_rotary_factor"], ROTARY_DIM)
        self.assertEqual(config["rope_parameters"]["rope_theta"], THETA)
        # Sparse synthetic weights, with the same projection row order as the
        # checkpoint. Include one coordinate beyond RoPE and pair 31/63.
        matrix = [[0.0] * 4 for _ in range((HEADS + 1) * DIM)]
        for h in range(HEADS):
            matrix[h * DIM] = [h + 1, 0.5, 0.0, 0.0]
            matrix[h * DIM + 32] = [0.0, 0.0, 1.0, -h]
            matrix[h * DIM + 63] = [1.0, 0.0, 0.0, -2.0]
            matrix[h * DIM + 72] = [0.0, 0.0, 0.0, 1.0]
        matrix[HEADS * DIM] = [1.0, 0.0, -1.0, 0.0]
        matrix[HEADS * DIM + 32] = [0.0, -1.0, 0.0, 0.0]
        matrix[HEADS * DIM + 72] = [0.0, 0.0, 0.5, 1.0]
        queries, raw_key = project(matrix, [2.0, 4.0, -2.0, 0.5], vector((0, 0.25), (32, -0.5), (72, 0.5)), 13)
        self.assertEqual(raw_key, vector((0, 4.0), (32, -4.0), (72, -0.5)))
        for h, q in enumerate(queries):
            a, b = 4.0 + 2.0 * h, -2.0 - h / 2
            rms = math.sqrt((a * a + b * b + 1.25) / 128 + 1e-6)
            c, s = math.cos(13), math.sin(13)
            small_angle = 13 / 1e7 ** (31 / 32)
            expected = vector((0, (1.25 * a * c - 0.5 * b * s) / rms),
                              (32, (0.5 * b * c + 1.25 * a * s) / rms),
                              (31, -math.sin(small_angle) / rms), (63, math.cos(small_angle) / rms), (72, 0.75 / rms))
            self.assertLess(max(abs(x - y) for x, y in zip(q, expected)), 1e-12)

    def test_k_means_raw_before_norm_and_rotates_at_first_position(self):
        raw = [vector((0, a), (32, b), (72, c)) for a, b, c in [(4, -1, 1), (8, 2, -2), (-4, 3, 5), (0, 0, 0)]]
        k = pool_key(raw, 4, vector((32, -0.5)))  # Mean = (2, 1, 1).
        rms = math.sqrt(6 / 128 + 1e-6)
        self.assertAlmostEqual(k[0], (2 * math.cos(4) - 0.5 * math.sin(4)) / rms)
        self.assertAlmostEqual(k[32], (0.5 * math.cos(4) + 2 * math.sin(4)) / rms)
        self.assertAlmostEqual(k[72], 1 / rms)

    def test_sum_of_positive_dots_causal_mask_and_cutoff_ties(self):
        queries = [vector((0, 1)), vector((0, -2)), vector((1, 1)), vector((2, 1))]
        self.assertAlmostEqual(score(queries, vector((0, 2), (1, 3), (2, -9))), 5 / math.sqrt(128))
        self.assertAlmostEqual(score(queries, vector((0, -2), (1, -3), (2, 9))), 13 / math.sqrt(128))
        scores = [0.0] * 512 + [1.0, 100.0]  # The last key is present but future.
        for visible in (1, 2, 3, 4, *range(2047, 2052)):
            self.assertEqual(selected_rows(scores, visible), list(range(visible)))
        for tail in range(GROUP):
            visible = 2052 + tail
            rows = selected_rows(scores, visible)
            # First 511 groups win the zero-score tie; group 512 wins on
            # score. Do not select the future key, even with some of its tail.
            self.assertEqual(rows, list(range(2044)) + list(range(2048, visible)))
            self.assertEqual(len(rows), BUDGET + tail)

    def test_rollback_preserves_open_group_and_matches_clean_replay(self):
        weights = vector((32, -0.5))
        cache = CompressorFixture(weights)
        clean = []

        def stage(values, keep):
            rows = [vector((0, x), (32, 1 - x), (72, x * x)) for x in values]
            cache.stage(rows)
            all_rows = clean + rows
            for pos in range(len(clean), len(all_rows)):
                prefix = all_rows[:pos + 1]
                expected = [pool_key(prefix[i:i + GROUP], i, weights) for i in range(0, len(prefix) - GROUP + 1, GROUP)]
                self.assertEqual(cache.visible_keys(pos), expected)
            cache.commit(keep)
            clean.extend(rows[:keep])
            self.assertEqual(cache.committed, len(clean))

        stage([1, 3, 5, 7], 4)
        stage([2, 4], 2)
        stage([6, 11, 12, 13], 1)  # Group 1 closes in a rejected lane.
        old_key = cache.keys[1]
        self.assertEqual(len(cache.visible_keys(6)), 1)  # Ignore the stale key; tail has 3 rows.
        stage([-9, 8, 9, 10], 2)  # Wrap the ring without clobbering rows 4..6.
        self.assertNotEqual(cache.keys[1], old_key)
        repaired = cache.keys[1]
        stage([1, 2, 13, 14], 0)  # Reject the entire batch, including the next group.
        stage([-4, -7, 4, 6], 4)
        self.assertEqual(cache.keys[1], repaired)


if __name__ == "__main__":
    unittest.main()
