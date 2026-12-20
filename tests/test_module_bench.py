"""CPU checks for project benchmarks, using the local SDK linker when installed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import bench
from graph import FileCache
from ir_parser import parse_text
import modules
import projects
import variants

from studio_fixtures import EXAMPLES, NEMO, QWEN
GUIDE = EXAMPLES / "guide/checks-and-benchmarks"
HAS_SDK = Path(bench.LOOM_LINK).is_file()
RELU = "nc_relu_sqr_clamp16_inplace"


class ModuleBenchmarkTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / ".synagent/scratch/module-bench"
        scratch.mkdir(parents=True, exist_ok=True)
        session = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(session.cleanup)
        self.var = Path(session.name)
        self.cache = FileCache()

    def nemo(self):
        if not HAS_SDK or not (NEMO / "program/nc_epoch.loom").is_file():
            self.skipTest("Local SDK and NemoChonk required")
        p = projects.Project(str(NEMO), projects.files(str(NEMO)))
        caller = str(NEMO / "program/nc_epoch.loom")
        owner = modules.definition(p, caller, RELU)
        sites = modules.sites(p, self.cache, self.cache.get(owner), RELU)
        self.assertIn("program/nc_verify.loom", {s["rel"] for s in sites})
        site = next(s for s in sites if s["file"] == caller)
        return p, owner, dict(file=caller, command=site["command"], nodeIds=[site["id"]],
                              name="relu", tokens=4, params={RELU + ".cols": 4096})

    def test_project_module(self):
        project, owner, body = self.nemo()
        result = bench.prepare(body, self.cache, self.var, project=project)
        self.assertEqual(result["linked"]["sources"][RELU], owner)
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["argInfo"][-1]["bytes"], 65536)
        self.assertEqual(result["cases"][0]["outputs"], ["x_arg"])
        self.assertIn("func.def inline @nc_relu_sqr_clamp16_f32", result["moduleSource"])
        self.assertNotIn("kernel.decl", result["moduleSource"])
        self.assertNotIn("@nc_packet_decode", result["moduleSource"])
        with self.assertRaisesRegex(ValueError, "root"):
            bench.prepare(body, self.cache, self.var)
        verify = bench.prepare(dict(body, mode="verify"), self.cache, self.var, project=project)
        self.assertIn("check.expect.equal", verify["moduleSource"])
        with self.assertRaisesRegex(ValueError, "changed"):
            bench.run(dict(suite="relu", mode="capture", digest=result["digest"]), self.cache, self.var)

    def test_missing_and_small_arguments_block_execution(self):
        p, _, body = self.nemo()
        for request in [dict(body, params={}), dict(body, bufferBytes={RELU + ".x_arg": 128}),
                        dict(body, params={RELU + ".cols": 128})]:
            prepared = bench.prepare(request, self.cache, self.var, project=p)
            self.assertTrue(prepared["issues"])
            with patch.object(bench, "_run_tool") as execute:
                with self.assertRaises(ValueError):
                    bench.run(dict(suite="relu", mode="capture"), self.cache, self.var)
                execute.assert_not_called()

    def test_packed_views_include_metadata_and_require_known_offsets(self):
        source = """kernel.def @pack(%rows: index, %width: index) {
} launch(%rows_arg: index, %width_arg: index, %x: buffer, %xq: buffer) {
  %zero = index.constant 0 : offset
  %c32 = index.constant 32 : index
  %groups = index.div %width_arg, %c32 : index
  %input = buffer.view %x[%zero] : buffer -> view<[%rows_arg]x[%groups]x32xf32>
  %data = buffer.view %xq[%zero] : buffer -> view<[%rows_arg]x[%groups]x8xi32>
  %stride = index.cast %width_arg : index to offset
  %off = index.scale %rows_arg, %stride : index, offset -> offset
  %meta = buffer.view %xq[%off] : buffer -> view<[%rows_arg]x[%groups]x2xf32>
  kernel.return
}
"""
        def sizes(text):
            return bench._dense_sizes(parse_text(text).by_name("pack"), dict(rows=4, width=5120))
        self.assertEqual(sizes(source), dict(x=81920, xq=25600))
        self.assertEqual(sizes(source.replace("[%off]", "[%unknown]")), dict(x=81920))

    @unittest.skipUnless(HAS_SDK and QWEN.is_file(), "Local SDK and Qwen required")
    def test_qwen_quant_and_matvec_at_four_tokens(self):
        root = str(QWEN.parents[1])
        project = projects.Project(root, projects.files(root))
        cmd = self.cache.get(str(QWEN)).by_name("llm_verify")
        quant, mv = "g_quant_q8", "g_mv_q8_0_k5120_t4_q8_r2"
        launches = [next(s for s in cmd.statements if s.op == "kernel.launch" and s.callee == name)
                    for name in (quant, mv)]
        body = dict(file=str(QWEN), name="inputs", command=cmd.name, tokens=4,
                    nodeIds=[f"n{s.index}" for s in launches])
        plan = bench.prepare(body, self.cache, self.var, project=project)
        self.assertEqual(plan["issues"], [])
        args = {a["kernel"] + "." + a["arg"]: a.get("bytes", a.get("value"))
                for a in plan["argInfo"]}
        self.assertEqual(args, {
            quant + ".rows": 4, quant + ".width": 5120, quant + ".x": 81920,
            quant + ".xq": 25600, mv + ".tokens": 4, mv + ".n": 10240,
            mv + ".accumulate": 0, mv + ".x": 25600, mv + ".w": 55705600, mv + ".y": 163840,
        })
        short = {quant + ".x": 244, quant + ".xq": 6665, mv + ".x": 20480}
        plan = bench.prepare(dict(body, bufferBytes=short), self.cache, self.var, project=project)
        self.assertCountEqual(plan["issues"], [f"{k} needs at least {args[k]} bytes" for k in short])

    def test_library_variant(self):
        p, owner, body = self.nemo()
        pf = self.cache.get(owner)
        original = Path(owner).read_bytes()
        base = variants.describe(self.var, pf, RELU)
        edit = base["source"].replace("  kernel.return", "  // Trial\n  kernel.return")
        saved = variants.edit(self.var, pf, dict(name=RELU, hash=base["hash"], source=edit), save=True)
        request = dict(body, file=owner, caller=body["file"], variant=saved["id"])
        pair = variants.compare(self.var, self.cache, request, project=p)
        self.assertNotEqual(pair["baseline"]["digest"], pair["candidate"]["digest"])
        self.assertEqual(pair["caller"], body["file"])
        self.assertEqual(pair["file"], owner)
        self.assertEqual(bench.comparisons(self.var, owner), bench.comparisons(self.var, body["file"]))
        self.assertEqual(Path(owner).read_bytes(), original)
        with self.assertRaises(ValueError):
            variants.compare(self.var, self.cache, request)

    @unittest.skipUnless(HAS_SDK and GUIDE.is_dir(), "Local SDK guide required")
    def test_authored_subset(self):
        project = projects.Project(str(GUIDE), projects.files(str(GUIDE)))
        request = dict(file=str(GUIDE / "tests.loom"), name="copy", mode="authored",
                       benchmarks=["copy_i32_seed_1002"])
        result = bench.prepare(request, self.cache, self.var, project=project)
        self.assertIn("kernel.def", result["moduleSource"])
        self.assertIn("check.expect.equal", result["moduleSource"])
        self.assertNotIn("@copy_i32_sweep", result["moduleSource"])
        with self.assertRaises(ValueError):
            bench.prepare(dict(request, benchmarks=["other"]), self.cache, self.var, project=project)

    @unittest.skipUnless(HAS_SDK and GUIDE.is_dir(), "Local SDK guide required")
    def test_tests_outside_manifest(self):
        for name in ("tests.loom", "kernel.loom"):
            (self.var / name).write_bytes((GUIDE / name).read_bytes())
        (self.var / "model.json").write_text(json.dumps({
            "programs": {"copy": {"inputs": ["kernel.loom"]}}}))
        p = projects.Project(str(self.var), projects.files(str(self.var)))
        request = dict(file=str(self.var / "tests.loom"), name="copy", mode="authored")
        result = bench.prepare(request, self.cache, self.var, project=p)
        self.assertIn("kernel.def", result["moduleSource"])
        self.assertEqual(result["linked"]["libraryCount"], 1)

    def test_scope_and_ambiguity(self):
        for name in ("main", "a", "b"):
            (self.var / (name+".loom")).write_text("kernel.def @copy() {\n}\n" if name != "main" else "")
        p = projects.Project(str(self.var), projects.files(str(self.var)))
        with self.assertRaisesRegex(ValueError, "Multiple"):
            modules.definition(p, str(self.var / "main.loom"), "copy")
        with self.assertRaises(ValueError):
            modules.definition(p, str(ROOT / "other.loom"), "copy")
        with self.assertRaises(ValueError):
            bench.read_run(self.var, "..", "20260101-120000-0123456789abcdef")

    def test_scenario_checks_before_timing(self):
        info = bench._store(self.var, "example", "authored", "// stub", [], [])
        report = dict(trial_count=1, trials=[dict(passed=True, expectations=dict(
            expectation_count=1, passed_count=1))])
        measurement = dict(operation_timing_ns=dict(count=1000, mean=19394, min=18599, p50=19269),
                           timing_interpretation=dict(score="operation_timing_ns"),
                           physical_dispatches_per_logical_operation=3)
        timings = dict(work_items=[dict(state="ok", benchmark="stages", configuration_ordinal=2,
                            trial_ordinal=1, measurement=measurement, correctness=dict(state="passed"))])
        def tool(argv, cwd):
            if argv[0] == bench.LOOM_BENCH:
                self.assertIn("--scenario-correctness=true", argv)
            return dict(returncode=0, stderr="", stdout=json.dumps(
                report if argv[0] == bench.LOOM_TEST else timings))
        with patch.object(bench, "_run_tool", side_effect=tool) as execute:
            result = bench.run(info, self.cache, self.var)
            row, = result["timings"]
            self.assertEqual((row["configuration"], row["trial"], row["dispatches"]), (2, 1, 3))
            self.assertEqual(row["meanMs"], 0.019394)
            self.assertEqual(bench.read_run(self.var, "example", result["runId"])["timings"], [row])
            report["trials"][0]["passed"] = False
            failed = bench.run(info, self.cache, self.var)
            self.assertFalse(failed["passed"])
            self.assertNotIn("timings", failed)
            self.assertEqual(execute.call_count, 3)


if __name__ == "__main__":
    unittest.main()
