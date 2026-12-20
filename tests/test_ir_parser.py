"""Tests for the Loom IR parser. Run: python3 tests/test_ir_parser.py"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))

from ir_parser import parse_file, build_use_def, kernel_buffer_access  # noqa: E402

from studio_fixtures import EXAMPLES as EX, QWEN
MODEL = QWEN.parent
requires_model = unittest.skipUnless(QWEN.is_file(), "Needs the Qwen hybrid program")
requires_copy = unittest.skipUnless((EX / "guide/checks-and-benchmarks/kernel.loom").is_file(),
                                    "Needs the Loom copy example")


def write_tmp(content: str, name: str = "tmp.loom") -> str:
    path = os.path.join(os.path.dirname(__file__), name)
    with open(path, "w") as f:
        f.write(content)
    return path


class TestKernelParsing(unittest.TestCase):
    @requires_copy
    def test_copy_i32(self):
        pf = parse_file(f"{EX}/guide/checks-and-benchmarks/kernel.loom")
        self.assertEqual(pf.warnings, [])
        k = pf.by_name("copy_i32")
        self.assertIsNotNone(k)
        self.assertEqual(k.kind, "kernel")
        self.assertEqual(k.export_name, "copy_i32")
        self.assertEqual(k.launch_args,
                         [("input", "buffer"), ("output", "buffer")])
        ops = [s.op for s in k.statements]
        self.assertIn("buffer.view", ops)
        self.assertIn("view.load", ops)
        self.assertIn("view.store", ops)
        self.assertEqual(k.statements[-1].op, "kernel.return")

    @requires_copy
    def test_buffer_access(self):
        pf = parse_file(f"{EX}/guide/checks-and-benchmarks/kernel.loom")
        k = pf.by_name("copy_i32")
        access = kernel_buffer_access(k)
        self.assertEqual(access.get("input"), {"read"})
        self.assertEqual(access.get("output"), {"write"})

    @requires_copy
    def test_launch_config_separate(self):
        pf = parse_file(f"{EX}/guide/checks-and-benchmarks/kernel.loom")
        k = pf.by_name("copy_i32")
        cfg_ops = [s.op for s in k.config_statements]
        self.assertIn("kernel.launch.config", cfg_ops)
        body_ops = [s.op for s in k.statements]
        self.assertNotIn("kernel.launch.config", body_ops)

    @requires_model
    def test_workload_args(self):
        pf = parse_file(f"{MODEL}/llm.loom")
        k = pf.by_name("g_quant_q8")
        self.assertEqual(k.workload_args,
                         [("rows", "index"), ("width", "index")])
        self.assertEqual([a for a, _ in k.launch_args],
                         ["rows_arg", "width_arg", "x", "xq"])
        access = kernel_buffer_access(k)
        self.assertEqual(access.get("x"), {"read"})
        self.assertEqual(access.get("xq"), {"write"})


class TestCommandParsing(unittest.TestCase):
    @unittest.skipUnless((EX / "guide/command-programs/model.loom").is_file(), "Needs Loom examples")
    def test_serial_concurrent(self):
        pf = parse_file(f"{EX}/guide/command-programs/model.loom")
        self.assertEqual(pf.warnings, [])
        two_layer = pf.by_name("two_layer")
        self.assertEqual(two_layer.end_line, 16)
        launches = [s for s in two_layer.statements
                    if s.op == "command.launch"]
        self.assertEqual(len(launches), 2)
        self.assertEqual(launches[0].callee, "project_layer")
        self.assertEqual(launches[0].grid, ["first_layer", "element_count"])
        self.assertEqual(launches[0].args, ["parameters", "input", "hidden"])
        self.assertEqual(launches[0].regions, ["command.serial"])
        two_branch = pf.by_name("two_branch")
        blaunch = [s for s in two_branch.statements
                   if s.op == "command.launch"]
        self.assertEqual(blaunch[0].regions, ["command.concurrent"])

    def test_scf_if_else_regions(self):
        src = """func.def @f(%c: i1) -> (i1) {
  %r = scf.if %c -> (i1) {
    %t = scalar.constant true : i1
    scf.yield %t : i1
  } else {
    %f = scalar.constant false : i1
    scf.yield %f : i1
  }
  func.return %r : i1
}
"""
        path = write_tmp(src, "tmp_if.loom")
        pf = parse_file(path)
        self.assertEqual(pf.warnings, [])
        d = pf.by_name("f")
        self.assertEqual(d.end_line, 10)
        ifs = [s for s in d.statements if s.op == "scf.if"]
        self.assertEqual(len(ifs), 1)
        self.assertEqual(ifs[0].results, ["r"])
        yields = [s for s in d.statements if s.op == "scf.yield"]
        self.assertEqual(yields[0].regions, ["scf.if"])
        self.assertEqual(yields[1].regions, ["scf.else"])
        os.unlink(path)

    def test_scf_for_loop_var(self):
        src = """func.def @f(%n: index) -> (f32) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %zero = scalar.constant 0.0 : f32
  %total = scf.for %i = [%c0 to %n step %c1](%acc = %zero : f32) -> (f32) {
    %v = scalar.constant 1.0 : f32
    %next = scalar.addf %acc, %v : f32
    scf.yield %next : f32
  }
  func.return %total : f32
}
"""
        path = write_tmp(src, "tmp_for.loom")
        pf = parse_file(path)
        self.assertEqual(pf.warnings, [])
        d = pf.by_name("f")
        fors = [s for s in d.statements if s.op == "scf.for"]
        self.assertEqual(len(fors), 1)
        f = fors[0]
        self.assertIn("i", f.results)          # loop var defined here
        self.assertIn("acc", f.results)        # iter arg defined here
        self.assertNotIn("i", f.operands)      # not a use
        self.assertIn("n", f.operands)         # bound is a use
        self.assertIn("zero", f.operands)      # init is a use
        inner = [s for s in d.statements if s.op == "scalar.addf"]
        self.assertEqual(inner[0].regions, ["scf.for"])
        os.unlink(path)

    def test_scf_for_multiple_iter_args(self):
        src = """func.def @f(%n: index) -> (f32) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %zero = scalar.constant 0.0 : f32
  %a, %b = scf.for %i = [%c0 to %n step %c1](%acc = %zero : f32, %acc2 = %zero : f32) -> (f32, f32) {
    %next = scalar.addf %acc, %acc2 : f32
    scf.yield %next, %next : f32, f32
  }
  func.return %a : f32
}
"""
        path = write_tmp(src, "tmp_for2.loom")
        pf = parse_file(path)
        self.assertEqual(pf.warnings, [])
        d = pf.by_name("f")
        f = [s for s in d.statements if s.op == "scf.for"][0]
        self.assertIn("i", f.results)
        self.assertIn("acc", f.results)
        self.assertIn("acc2", f.results)       # second iter arg, after comma
        self.assertIn("zero", f.operands)      # both inits are uses
        os.unlink(path)

    def test_compact_def_after_closer(self):
        src = """func.def @a() {
  func.return
}
func.def @b() {
  func.return
}
kernel.def @k() {
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
} launch(%x: buffer) {
  kernel.return
}
"""
        # compact style: no space between } and next header
        src = src.replace("}\nfunc.def @b", "}func.def @b")
        src = src.replace("}\nkernel.def @k", "}kernel.def @k")
        path = write_tmp(src, "tmp_compact.loom")
        pf = parse_file(path)
        self.assertEqual(pf.warnings, [])
        self.assertIsNotNone(pf.by_name("a"))
        self.assertIsNotNone(pf.by_name("b"))
        k = pf.by_name("k")
        self.assertIsNotNone(k)
        self.assertEqual(k.launch_args, [("x", "buffer")])
        os.unlink(path)


@requires_model
class TestLayerMarkers(unittest.TestCase):
    def test_layer_markers(self):
        pf = parse_file(f"{MODEL}/llm.loom")
        self.assertEqual(len(pf.layer_markers), 128)
        self.assertEqual(pf.layer_markers[0][1], "layer 0 (gated delta-net)")
        # statements after a marker carry the layer label
        adv = pf.by_name("llm_advance")
        layered = [s for s in adv.statements if "layer" in s.extra]
        self.assertTrue(len(layered) > 1000)
        self.assertEqual(layered[0].extra["layer"], "layer 0 (gated delta-net)")

    def test_layer_labels_do_not_leak_across_definitions(self):
        pf = parse_file(f"{MODEL}/llm.loom")
        # qwen_pair is defined after the last layer marker; its launches
        # must not inherit the previous definition's layer label
        qp = pf.by_name("qwen_pair")
        launches = [s for s in qp.statements
                    if s.op in ("kernel.launch", "command.launch")]
        self.assertTrue(len(launches) > 1000)
        leaked = [s for s in launches if s.extra.get("layer")]
        self.assertEqual(leaked, [])


@requires_model
class TestBigFile(unittest.TestCase):
    def test_llm_loom_clean(self):
        pf = parse_file(f"{MODEL}/llm.loom")
        self.assertEqual(pf.warnings, [])
        self.assertEqual(len(pf.kernels()), 148)
        self.assertEqual(len(pf.commands()), 7)
        adv = pf.by_name("llm_advance")
        launches = [s for s in adv.statements
                    if s.op in ("kernel.launch", "command.launch")]
        self.assertEqual(len(launches), 3917)
        # every launch has a callee
        self.assertTrue(all(s.callee for s in launches))

    def test_all_package_files_clean(self):
        import glob
        for path in sorted(glob.glob(f"{MODEL}/*.loom")):
            pf = parse_file(path)
            if pf.dialect != "loom":
                continue
            self.assertEqual(pf.warnings, [], f"{path}: {pf.warnings[:3]}")

    def test_foreign_dialect_detected(self):
        pf = parse_file(f"{MODEL}/resident_ffn.loom")
        self.assertEqual(pf.dialect, "native-aie2p")


class TestUseDef(unittest.TestCase):
    @requires_copy
    def test_use_def_chain(self):
        pf = parse_file(f"{EX}/guide/checks-and-benchmarks/kernel.loom")
        k = pf.by_name("copy_i32")
        def_map, use_map = build_use_def(k)
        # input_view defined by the buffer.view statement
        view_st = [s for s in k.statements if s.op == "buffer.view"][0]
        self.assertEqual(def_map["input_view"], view_st.index)
        # view.load uses input_view
        load_st = [s for s in k.statements if s.op == "view.load"][0]
        self.assertIn("input_view", use_map[load_st.index])
        # launch args are roots (-1)
        self.assertEqual(def_map["input"], -1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
