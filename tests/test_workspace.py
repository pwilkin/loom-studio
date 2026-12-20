"""Static dispatch, semantic groups, editing and assistant grounding (CPU only)."""
from pathlib import Path
import tempfile
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import analysis
import assistant
import graph
import variants
from ir_parser import parse_text, definition_source

from studio_fixtures import QWEN
MV = "g_mv_q4_k_k5120_t4_q8"


class Dispatch(unittest.TestCase):
    def test_scoped_conditions(self):
        pf = parse_text("""command.def public @run() launch() {
  %t = config.get @llm.tokens : index
  %flag = config.get @other : index
  %one = index.constant 1 : index
  %yes = index.cmp eq, %t, %one : index
  scf.if %yes {
    %check = index.cmp eq, %flag, %one : index
    scf.if %check {
      kernel.launch @x() : []()
    } else {
      kernel.launch @y() : []()
    }
  } else {
    kernel.launch @z() : []()
  }
  command.return
}
""")
        def states(tokens, **cfg):
            return [x["state"] for x in analysis.dispatch(pf, "run", tokens, config=cfg)["sites"]]
        self.assertEqual(states(1), ["unknown", "unknown", "inactive"])
        self.assertEqual(states(1, other=0), ["inactive", "active", "inactive"])
        self.assertEqual(states(2), ["inactive", "inactive", "active"])
        with self.assertRaises(ValueError):
            states(0)


@unittest.skipUnless(QWEN.exists(), "needs the Qwen hybrid program")
class Workspace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = graph.FileCache()
        cls.pf = cls.cache.get(str(QWEN))

    def setUp(self):
        scratch = ROOT / ".synagent/scratch/gen-studio/workspace"
        scratch.mkdir(parents=True, exist_ok=True)
        session = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(session.cleanup)
        self.root = Path(session.name)

    def describe(self, name=MV):
        return variants.describe(self.root, self.pf, name)

    def save(self, data, **kwargs):
        return variants.edit(self.root, self.pf, dict(name=data["name"], hash=data["hash"],
                             fileHash=data["fileHash"], **kwargs), True)

    def test_branch_boundaries(self):
        for command, tokens, line, expected in (
                ("llm_advance", 8, 45848, "active"), ("llm_advance", 9, 45848, "inactive"),
                ("llm_advance", 16, 45850, "active"), ("llm_advance", 17, 45850, "inactive"),
                ("llm_dflash_warm", 4, 74944, "active"), ("llm_dflash_warm", 5, 74944, "inactive"),
                ("llm_dflash_warm", 8, 74947, "inactive")):
            sites = analysis.dispatch(self.pf, command, tokens)["sites"]
            site = next(x for x in sites if x["line"] == line)
            self.assertEqual(site["state"], expected)
            self.assertTrue(site["conditions"])
            self.assertIn("llm.tokens", site["conditions"][0]["expression"])

    def test_mapping(self):
        summary = graph.file_summary(self.pf)
        family = next(g for g in summary["kernelFamilies"] if g["family"]=="g_mv_q4_k_k5120_q8")
        self.assertEqual(family["count"], 10)
        self.assertEqual(summary["kernelMetadata"][MV]["parameters"]["lanes"], 160)
        kg = graph.kernel_graph(self.pf, MV)
        dots = next(g for g in kg["groups"] if g["label"] == "Integer dot products")
        self.assertEqual(dots["ops"]["vector.dot4i"], 32)
        self.assertTrue(dots["inputs"])
        self.assertCountEqual([n["id"] for n in kg["nodes"]], [i for g in kg["groups"] for i in g["ids"]])

    def test_unrolled_stages(self):
        for name, label in (("g_gdn_conv", "Convolve channels and apply SiLU"),
                            ("g_gemm_q4_k_store_m256", "Matrix multiply and accumulate"),
                            (MV, "Load quantized activations")):
            kg = graph.kernel_graph(self.pf, name)
            stage = next(g for g in kg["groups"] if g["label"] == label)
            self.assertEqual(len(stage["repetitions"]), 4)
            self.assertEqual(stage["repetitions"][0]["start"],stage["line"])
            self.assertEqual(stage["repetitions"][-1]["end"],stage["endLine"])

    def test_edit_lineage_and_export(self):
        d = self.describe()
        edited = d["source"].replace("  kernel.return", "  // keep me\n  kernel.return")
        saved = self.save(d, source=edited)
        result = self.save(d, parent=saved["id"], settings=dict(R=8))
        self.assertIn("// keep me", result["source"])
        self.assertEqual(result["parameters"]["R"], 8)
        self.assertTrue(result["provenance"]["preservedEdits"])
        self.assertEqual(len(self.describe()["variants"]), 2)
        exported = variants.export_program(self.root, self.pf, result["id"])
        self.assertEqual(exported, QWEN.read_text().replace(d["source"], result["source"]))
        self.assertEqual(variants.digest(QWEN.read_text()), result["fileHash"])
        self.assertEqual(variants.load(self.root, self.pf, saved["id"])["source"], edited)
        with self.assertRaises(ValueError):
            self.save(d, source=edited, sourceHash="wrong")
        with self.assertRaises(ValueError):
            self.save(d, source=edited.replace("kernel.return",""))
        with self.assertRaises(ValueError):
            self.save(d, source=edited+edited)
        with self.assertRaises(ValueError):
            self.save(dict(d, hash="wrong"), settings=dict(R=8))
        with self.assertRaises(ValueError):
            self.save(d, settings=dict(R=5))
        with self.assertRaises(ValueError):
            variants.load(self.root, self.pf, "../secrets")

    def test_modified_source_and_conflict(self):
        d = self.describe("g_gdn_norm_gate")
        self.assertTrue(d["diff"])
        self.assertFalse(self.save(d, settings={})["diff"])
        self.assertTrue(self.save(d, settings={}, cleanGeneration=True)["diff"])
        with self.assertRaisesRegex(ValueError, "conflict"):
            variants._reapply("a\nb\nc\n", "a\nx\nc\n", "a\ny\nc\n")

    def test_base_and_guard(self):
        d = self.describe("g_gdn_qk_norm")
        saved = self.save(d, scope="base", source=d["source"].replace("  kernel.return", "  // base\n  kernel.return"))
        self.assertIn("// base",saved["related"][d["name"]+"_lv"])
        guard = self.describe("g_gdn_qk_norm_lv")
        edit = guard["source"].replace("  %lv_live =", "  // shared\n  %lv_live =")
        saved = self.save(guard, scope="transformation", source=edit)
        self.assertEqual(len(saved["affected"]),7)
        self.assertEqual(variants.export_program(self.root,self.pf,saved["id"]).count("// shared"),7)
        with self.assertRaises(ValueError):
            self.save(guard, scope="transformation", source=edit.replace("  kernel.return","  // extra\n  kernel.return"))

    def test_compact_header(self):
        lines = QWEN.read_text().splitlines(True)
        for name in ("native_publish","g_gemm_q8_0_store_m256_rt"):
            k = self.pf.by_name(name)
            source = definition_source(lines,k)
            self.assertEqual(len(parse_text(source).definitions),1)
            d=self.describe(name)
            v=self.save(d, source=source.replace("kernel.return","// new\n  kernel.return"))
            exported=variants.export_program(self.root,self.pf,v["id"])
            self.assertEqual(exported.replace("// new\n  kernel.return","kernel.return"),"".join(lines))

    def test_context_and_result_binding(self):
        d = self.describe()
        item = self.save(d,settings=dict(R=8))
        history = self.root / "comparisons"
        history.mkdir()
        record=dict(file=self.pf.path,kernel=MV,variant=item["id"],timestamp=1,status="verified",speedup=1.02)
        (history/"example.json").write_text(json.dumps(record))
        ctx=assistant.build_context(dict(file=self.pf.path,command="llm_dflash_warm",
                nodeIds=[d["sites"][0]["id"]],variant=item["id"],tokens=4),self.cache,self.root)
        self.assertEqual(ctx["dispatch"]["sites"][0]["state"],"active")
        self.assertEqual(ctx["generation"]["comparisons"],[record])
        self.assertEqual(ctx["generation"]["variants"][0]["id"],item["id"])
        self.assertEqual(ctx["variant"]["parameters"]["R"],8)
        self.assertEqual(ctx["generation"]["parameters"]["R"],16)
        self.assertEqual(ctx["generation"]["sites"][0]["line"],74944)


if __name__=="__main__":
    unittest.main()
