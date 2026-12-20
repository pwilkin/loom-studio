"""Generator coverage, source maps and candidate isolation. CPU only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import generation
from ir_parser import parse_file, parse_text
from starter import gen_llm

from studio_fixtures import QWEN as MODEL
MV = "g_mv_q4_k_k5120_t4_q8"
GEMM = "g_gemm_q4_k_store"


class GeneratorTests(unittest.TestCase):
    def test_trace_matches_exact_fragment(self):
        regions = {}
        text = gen_llm.mv("q6_k", 5120, TG=8, iq=True, swiglu=True,
                          chunk=4, regions=regions).lstrip("\n")
        lines = text.splitlines()
        self.assertEqual(len(regions["iq_dot"]), 8)
        self.assertEqual(len(regions["bfly_store"]), 2)
        for region in regions["iq_dot"]:
            w, j = region["weight"], region["slot"]
            fragment = "\n".join(lines[region["start"]-1:region["end"]])
            self.assertEqual(fragment, gen_llm.iq_dot("q6_k", w, j, f"%pa{w}_{j}"))
            self.assertEqual(fragment.count("vector.dot4i"), 8)

    def test_unsupported(self):
        pf = parse_text("")
        self.assertEqual(generation.inspect(pf, "other")["status"], "unknown")
        self.assertEqual(generation.inspect(pf, "other_m64")["status"], "inferred")
        for name in ("other", "g_mv_q4_k_k5121", "g_mv_f32_k5120_q8",
                     "g_mv_q4_k_k5120_pair", "g_gemm_none_store"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                generation.generate(pf, name, {})

    def test_invalid_settings(self):
        pf = parse_text("")
        for settings in (dict(R=True), dict(R="16"), dict(TG=3),
                         dict(TG=2.0), dict(MV_CHUNK=7), dict(K=4096),
                         dict(MV_BFLY_PERM=0), {"__class__": 1}, [("R", 4)]):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                generation.generate(pf, MV, settings)

    def test_invalid_transform(self):
        with self.assertRaises(ValueError):
            generation.derive_live("unrelated", "kernel.def @unrelated() {\n}\n")


@unittest.skipUnless(MODEL.is_file(), "Local Qwen3.8-27B hybrid package not installed")
class PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pf = parse_file(str(MODEL))
        cls.lines = MODEL.read_text().splitlines(True)

    def test_real_package(self):
        groups = {}
        for k in self.pf.kernels():
            with self.subTest(kernel=k.name):
                result = generation.inspect(self.pf, k.name)
                groups.setdefault(result["status"], set()).add(k.name)
                if not result["canGenerate"]:
                    continue
                actual = "".join(self.lines[k.line - 1:k.end_line])
                emitted = generation.generate(self.pf, k.name, result["settings"])
                source = emitted["source"]
                self.assertEqual(result["originalSHA256"], sha256(actual.encode()).hexdigest())
                self.assertEqual(result["emittedSHA256"], sha256(source.encode()).hexdigest())
                self.assertEqual(result["packageRevision"], generation.REVISION)
                self.assertEqual(result["origins"], emitted["provenance"]["origins"])
                self.assertEqual(source == actual, result["status"] in ("verified", "derived"))
                self.assertEqual(bool(result["diff"]), source != actual)
                if result["status"] == "derived":
                    self.assertEqual(result["base"], k.name[:-3])
                parsed = parse_text(source)
                self.assertFalse(parsed.warnings)
                self.assertEqual(len(parsed.definitions), 1)
                self.assertEqual(parsed.kernels()[0].launch_args, k.launch_args)
        self.assertEqual(len(groups["verified"]), 90)
        self.assertEqual(len(groups["derived"]), 7)
        self.assertEqual(groups["modified"], {"g_gdn_norm_gate", "g_attention_flash2"})

    def test_verified_line_map(self):
        info = generation.inspect(self.pf, MV)
        base = self.pf.by_name(MV).line - 1
        regions = {item["function"]: item["regions"] for item in info["origins"]}
        self.assertEqual(len(regions["iq_dot"]), 4)
        self.assertEqual(len(regions["iq_decode"]), 1)
        for fn, items in regions.items():
            for item in items:
                text = "".join(self.lines[base + item["start"]-1:base + item["end"]])
                if fn == "iq_decode":
                    self.assertIn("@g_q4_k_icodes", text)
                elif fn == "iq_dot":
                    self.assertEqual(text.count("vector.dot4i"), 8)
                    self.assertIn(f"%pa0_{item['slot']} =", text)
                elif fn == "bfly_store":
                    self.assertIn("kernel.subgroup.shuffle", text)

    def test_experiments(self):
        for name, changes, needle in (
                (MV, {"R": 8, "MV_CHUNK": 2}, "%rows_per = index.constant 8"),
                (GEMM, {"M": 256}, "%row_tiles = index.div %rows, %c256"),
                (GEMM, {"GEMM_N_FASTEST": 0}, "workgroups(%row_tiles, %out_tiles"),
                ("g_gdn_conv", {"GDN_CONV_UNROLL": 2}, "%cu1_k = index.constant 1"),
                ("g_gdn_recurrence", {"GDN_ROW_LANES": 16}, "kernel.launch.config"),
                ("g_attention_flash2", {"FLASH2_SPLIT": 0}, "%clanes = index.constant 192")):
            with self.subTest(name=name, settings=changes):
                item = generation.generate(self.pf, name, changes)
                source = item["source"]
                self.assertIn(needle, source)
                self.assertNotEqual(source, generation.generate(self.pf, name, {})["source"])
                parsed = parse_text(source)
                self.assertFalse(parsed.warnings)
                k = parsed.kernels()[0]
                self.assertEqual(k.name, name)
                self.assertEqual(k.export_name, name)
                self.assertEqual(k.launch_args, self.pf.by_name(name).launch_args)

    def test_independent_concurrent_requests(self):
        def generate(chunk):
            return generation.generate(self.pf, MV, dict(MV_CHUNK=chunk))
        with ThreadPoolExecutor(max_workers=4) as pool:
            candidates = list(pool.map(generate, [1, 2, 4, 8]*3))
        for candidate in candidates:
            chunk = candidate["settings"]["MV_CHUNK"]
            self.assertEqual(candidate["source"].count("vector.dot4i"), min(chunk, 4)*8)
            self.assertEqual(candidate["provenance"]["multiples"], {"n": 16})
        self.assertEqual(generation.inspect(self.pf, MV)["status"], "verified")


if __name__ == "__main__":
    unittest.main()
