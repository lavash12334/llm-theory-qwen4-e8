import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import bench_decode


def reply_for(query, with_trace=True):
    decoded = {
        "ms": 40.0, "verify_cycles": 1, "mtp_depth": query.get("mtp_depth", 1),
        "mtp_accepted": 0, "mtp_proposed": 0, "ngram_accepted": 0, "ngram_proposed": 0,
    }
    if with_trace and query["speculation"] == "adaptive":
        decoded["draft_policy"] = {"mtp_d2_probe": 1, "ngram_weak": 0}
    reply = {"decode": decoded, "generated_tokens": [8, 9]}
    if "verify_kernel" in query:
        reply["verify_kernel"] = query["verify_kernel"]
        decoded["verify_batches"] = [1, 0, 0, 0] if query["speculation"] == "off" else [0, 0, 0, 1]
        decoded["partial_rollbacks"] = int(query["speculation"] != "off")
    return reply


class BenchDecodeTests(unittest.TestCase):
    def run_bench(self, *args, with_trace=True, kernel_fault=None, reference_output=None):
        out = io.StringIO()
        queries = []

        def exchange(_proc, query):
            queries.append(query)
            reply = reply_for(query, with_trace)
            if reference_output is not None:
                reply["generated_tokens"] = reference_output[:query["max_new_tokens"]]
            if query.get("verify_kernel") == "q8_rows2" and query["max_new_tokens"] == 96:
                if kernel_fault == "echo":
                    reply["verify_kernel"] = "legacy"
                if kernel_fault == "schedule":
                    reply["decode"]["partial_rollbacks"] = 0
            return reply

        argv = ["bench_decode.py", "--engine", "fake.exe", "--cases", "story", "--warmup-tokens", "8", *args]
        with (
            patch.object(sys, "argv", argv),
            patch.object(bench_decode, "load_tokenizer"),
            patch.object(bench_decode, "make_prompt", return_value=[7]),
            patch.object(bench_decode, "resolve_engine", return_value="fake.exe"),
            patch.object(bench_decode, "exchange", side_effect=exchange),
            patch.object(bench_decode.subprocess, "Popen") as popen,
            patch.object(bench_decode.Path, "read_text", return_value=json.dumps({
                "max_new_tokens": 96, "cases": {"story": {"prompt": [7], "output": reference_output or [8, 9]}},
            })),
            redirect_stdout(out),
        ):
            popen.return_value.__enter__.return_value.returncode = 0
            bench_decode.main()
        return popen.call_args.args[0], queries, out.getvalue()

    def test_adaptive_runs_once_per_case_and_keeps_fixed_controls(self):
        command, queries, out = self.run_bench("--modes", "off", "auto", "adaptive", "--mtp-depth", "1", "2")
        variants = [(q["speculation"], q.get("mtp_depth")) for q in queries]
        self.assertEqual(variants, [("off", None), ("auto", None), ("auto", 2), ("adaptive", 2)] * 2)
        self.assertNotIn("--no-mtp", command)
        self.assertEqual(out.count("draft policy: mtp_d2_probe=1"), 2)
        self.assertIn("Greedy token parity within build: OK (3/3)", out)

    def test_adaptive_only_loads_mtp_and_sends_explicit_cap_one(self):
        command, queries, _out = self.run_bench("--modes", "adaptive", "--adaptive-cap", "1")
        self.assertNotIn("--no-mtp", command)
        self.assertEqual([q["mtp_depth"] for q in queries], [1, 1])

    def test_missing_adaptive_trace_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "adaptive draft policy reason counts"):
            self.run_bench("--modes", "adaptive", with_trace=False)

    def test_defaults_and_legacy_reverse_order_are_unchanged(self):
        command, queries, out = self.run_bench()
        self.assertEqual([q["speculation"] for q in queries], ["off", "ngram", "mtp", "auto"] * 2)
        self.assertTrue(all("mtp_depth" not in q for q in queries))
        self.assertTrue(all("verify_kernel" not in q for q in queries))
        self.assertNotIn("--bench-decode-kernels", command)
        self.assertNotIn("draft policy:", out)
        _, queries, _ = self.run_bench("--modes", "off", "auto", "--mtp-depth", "3", "2", "1")
        self.assertEqual([q.get("mtp_depth") for q in queries], [None, 3, 2, None] * 2)

    def test_kernel_abba_warms_both_paths_then_pairs_requests(self):
        command, queries, out = self.run_bench("--kernel-abba", "ssm-retain", "--reference", "ref.json",
                                               "--modes", "off", "auto", "--mtp-depth", "3")
        self.assertIn("--serve", command)
        self.assertIn("--bench-decode-kernels", command)
        self.assertEqual([q["speculation"] for q in queries], ["off", "auto", "auto", "off"] + ["auto"] * 4)
        self.assertEqual([q["verify_kernel"] for q in queries], [
            "legacy", "legacy", "ssm_retain", "legacy", "legacy", "ssm_retain", "ssm_retain", "legacy",
        ])
        self.assertEqual([q["max_new_tokens"] for q in queries], [8] * 3 + [96] * 5)
        self.assertIn("(5/5 measured, 3/3 warmup)", out)
        self.assertIn("matched controls: OK (2/2)", out)
        self.assertIn("parity vs off: OK (4/4)", out)

    def test_kernel_abba_rejects_ignored_kernel_and_changed_schedule(self):
        args = ("--kernel-abba", "q8-rows2", "--reference", "ref.json", "--modes", "auto")
        with self.assertRaisesRegex(RuntimeError, "did not confirm verifier kernel"):
            self.run_bench(*args, kernel_fault="echo")
        with self.assertRaisesRegex(RuntimeError, "rollback counts changed"):
            self.run_bench(*args, kernel_fault="schedule")

    def test_e8_abba_can_check_a_short_prefix_of_the_frozen_reference(self):
        _, queries, out = self.run_bench("--kernel-abba", "e8-group", "--reference", "ref.json", "--modes", "adaptive",
                                        "--max-new-tokens", "12", reference_output=list(range(96)))
        self.assertEqual([q["verify_kernel"] for q in queries], ["legacy", "e8_group"] + ["legacy", "e8_group", "e8_group", "legacy"])
        self.assertEqual([q["max_new_tokens"] for q in queries], [8, 8, 12, 12, 12, 12])
        self.assertIn("(4/4 measured, 2/2 warmup)", out)


if __name__ == "__main__":
    unittest.main()
