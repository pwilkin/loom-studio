"""CPU checks for paired benchmarks. No runtime or device calls."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import bench
from graph import FileCache

from studio_fixtures import QWEN
KERNEL = """kernel.def @copy(%tokens: index) {
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
} launch(%tokens_arg: index, %x: buffer, %y: buffer) {
  %zero = index.constant 0 : offset
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %vx = buffer.view %x[%zero] : buffer -> view<[%tokens]xf32>
  %vy = buffer.view %y[%zero] : buffer -> view<[%tokens]xf32>
  %i = kernel.workgroup.id<x> : index
  %v = view.load %vx[%i] : view<[%tokens]xf32> -> f32
  view.store %v, %vy[%i] : f32, view<[%tokens]xf32>
  kernel.return
}
"""
MODULE = KERNEL + """command.def public @forward() launch(%x: buffer, %y: buffer) {
  %t = config.get @llm.tokens : index
  kernel.launch @copy[%t](%t, %x, %y) : [index](index, buffer, buffer)
  command.return
}
"""


class CompareTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / ".synagent/scratch/gen-studio/bench"
        scratch.mkdir(parents=True, exist_ok=True)
        session = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(session.cleanup)
        self.var = Path(session.name)
        self.cache = FileCache()
        self.path = self.var / "source.loom"
        self.path.write_text(MODULE)
        self.body = self.request(self.path, "forward", "copy")
        self.tools = []
        self.failure = None
        fake = patch.object(bench, "_run_tool", side_effect=self.run_tool)
        self.mock = fake.start()
        self.addCleanup(fake.stop)

    def request(self, path, command, name):
        cmd = self.cache.get(str(path)).by_name(command)
        node = next(s for s in cmd.statements if s.callee == name)
        return dict(file=str(path), command=command, nodeIds=[f"n{node.index}"],
                    variant="alt", tokens=4)

    def run_tool(self, argv, cwd):
        side = Path(cwd).name.split("-")[-1]
        self.tools.append((Path(argv[0]).name, side))
        if argv[0] == bench.LOOM_BENCH:
            duration = 2000 if side == "baseline" else 1250
            report = dict(work_items=[dict(state="ok", measurement=dict(
                timing_ns=dict(count=10, mean=duration, p50=duration)))])
        else:
            module = Path(argv[1]).read_text()
            if side == "capture":
                import re
                rel = re.search(r'path\("([^"]+)"\)', module)[1]
                (Path(cwd) / rel).write_bytes(b"fixture")
            else:
                self.assertIn("check.expect.equal", module)
                self.assertEqual(next((Path(cwd) / "golden").glob("*.npy")).read_bytes(), b"fixture")
            report = dict(case_count=1, sample_count=1, failed_sample_count=0,
                          samples=[dict(passed=side != self.failure, expectations=dict(
                              passed_count=0 if self.failure == "missing" else 1))])
        return dict(returncode=0, stdout=json.dumps(report), stderr="")

    def experiment(self, **kw):
        return bench.compare({**self.body, **kw}, self.cache, self.var,
                             KERNEL.replace("  kernel.return", "  // alternate\n  kernel.return"))

    def test_prepare_only(self):
        result = self.experiment()
        self.mock.assert_not_called()
        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["outputs"], ["y"])
        self.assertNotEqual(result["baseline"]["digest"], result["candidate"]["digest"])
        self.assertEqual(self.path.read_text(), MODULE)
        for side in ("baseline", "candidate"):
            module = (self.var / "bench" / result[side]["suite"] / "module.loom").read_text()
            self.assertIn("tensor<16xi8>", module)
            self.assertEqual("// alternate" in module, side == "candidate")
            self.assertIn("seed base(1000)", module)

    def test_run_orders_checks_first_and_records_history(self):
        result = self.experiment(run=True)
        self.assertEqual(self.tools, [("loom-test", "capture"), ("loom-test", "baseline"),
                                      ("loom-test", "candidate"), ("loom-benchmark", "baseline"),
                                      ("loom-benchmark", "candidate")])
        self.assertEqual(result["status"], "verified")
        self.assertAlmostEqual(result["speedup"], 1.6)
        self.assertEqual(bench.comparisons(self.var, str(self.path), "copy", "alt"), [result])
        self.assertEqual(bench.comparisons(self.var, str(self.path), variant="other"), [])
        self.assertEqual(bench.comparisons(self.var, "other.loom"), [])

    def test_failures_block_timing(self):
        for self.failure in ("capture", "baseline", "candidate", "missing"):
            with self.subTest(self.failure):
                result = self.experiment(run=True)
                self.assertEqual(result["status"], "failed")
                self.assertNotIn("speedup", result)
                self.assertTrue(all(tool == "loom-test" for tool, _ in self.tools))

    def test_rejects_bad_workloads_and_mismatched_launch(self):
        for kw in [dict(tokens=-1), dict(tokens=6, multiples={"tokens": 4}),
                   dict(bufferBytes={"copy.y": 12}), dict(nodeIds=[]),
                   dict(params={"copy.tokens": "1\ninvalid"}), dict(command="invalid")]:
            with self.subTest(kw), self.assertRaises(ValueError):
                self.experiment(run=True, **kw)
        with self.assertRaises(ValueError):
            bench.compare(self.body, self.cache, self.var, KERNEL.replace("@copy", "@other"))
        self.mock.assert_not_called()

    @unittest.skipUnless(QWEN.is_file(), "No local hybrid program")
    def test_hybrid_shapes_and_helpers(self):
        from generation import generate
        pf = self.cache.get(str(QWEN))
        for name, cmd, settings, expected in [
            ("g_mv_q4_k_k5120_t4_q8", "llm_dflash_warm", {"R": 8},
             dict(w=2949120, x=40960, y=16384)),
            ("g_gemm_q4_k_store_m256", "llm_advance", {"M": 128},
             dict(w=50135040, scales=2048, x=2621440, y=17825792)),
            ("g_gdn_norm_gate", "llm_verify", {}, dict(weight=512, raw=98304, o=98304))
        ]:
            with self.subTest(name):
                request = self.request(QWEN, cmd, name)
                candidate = generate(pf, name, settings)
                request["multiples"] = candidate["provenance"]["multiples"]
                result = bench.compare(request, self.cache, self.var, candidate["source"])
                sizes = {i["arg"]: i["bytes"] for i in result["argInfo"] if "bytes" in i}
                self.assertTrue(expected.items() <= sizes.items(), sizes)
                self.assertEqual(result["outputs"], ["o" if name.startswith("g_gdn") else "y"])
                if name.startswith("g_mv"):
                    module = (self.var / "bench" / result["candidate"]["suite"] / "module.loom").read_text()
                    self.assertIn("func.def inline @g_k_metadata", module)
                    self.assertIn("func.def inline @g_store_row", module)
                    self.assertIn("check.expect.equal actual(%buf_g_mv_q4_k_k5120_t4_q8_y)", module)
        self.mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
