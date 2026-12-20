"""Project discovery, library resolution and host directory boundaries."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import projects
from ir_parser import kernel_buffer_access, parse_file
from mcp_server import project as mcp_result

LIBRARY = """kernel.def target(@device) @decode() {
} launch(%arg: buffer) {
  %buf = buffer.assume.noalias %arg : buffer
  %data = buffer.view %buf[%o] : buffer -> view<3xi32>
  %value = view.load %data[0] : view<3xi32> -> i32
  scf.if %pred {
    scf.yield %value : i32
  } else { scf.yield %zero : i32 }
}
func.def @later() {
  func.return
}
"""
from studio_fixtures import NEMO


class ProjectTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / ".synagent/scratch/open-project"
        scratch.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "release"
        self.root.mkdir()
        (self.root / "program").mkdir()
        self.source = self.root / "program/run.loom"
        self.source.write_text("""kernel.decl @decode()
command.def @helper() {
}
command.def public @sample_epoch() {
}
""")
        self.lib = self.root / "program/kernel.loom"
        self.lib.write_text(LIBRARY)
        (self.root / "other.loom").write_text(LIBRARY)
        self.manifest = self.root / "model.json"
        self.card = {"model": {"name": "Sample", "id": "test/model"}, "programs": {
            "demo": {"directory": "program", "inputs": [{"path": "run.loom"}],
                     "libraries": ["program/kernel.loom"]},
            "other": {"inputs": ["other.loom"]}}}
        self.manifest.write_text(json.dumps(self.card))

    def project(self):
        root = str(self.root)
        return projects.Project(root, projects.files(root))

    def test_select_entry_and_scope(self):
        self.assertEqual(projects.describe(str(self.root))["name"], "Sample")
        project = self.project()
        listing = project.listing()
        self.assertEqual(listing["entry"], {"file": str(self.source), "command": "sample_epoch"})
        self.assertEqual(project.roles["program/kernel.loom"], "Library")
        self.assertEqual(project.roles["program/run.loom"], "Input")
        links = project.links(str(self.source))
        self.assertEqual(links["kernel:decode"], [dict(file=str(self.lib), rel="program/kernel.loom", line=1)])
        response = mcp_result("program_query", dict(links=links, kernelFamilies=[], commands=[], layerMarkers=[]),
                              dict(dataset="definitions", query="kernel:decode"))
        self.assertEqual(response["rows"][0]["file"], str(self.lib))

    def test_ambiguity_and_local_body(self):
        self.card["programs"]["demo"]["libraries"].extend(["other.loom", "missing.loom"])
        self.manifest.write_text(json.dumps(self.card))
        project = self.project()
        self.assertIn("missing.loom", project.warning)
        self.assertEqual(len(project.links(str(self.source))["kernel:decode"]), 2)
        self.source.write_text(self.source.read_text() + LIBRARY)
        self.assertNotIn("kernel:decode", self.project().links(str(self.source)))
        self.assertGreater(parse_file(str(self.source)).by_name("decode").end_line, 5)

    def test_generated_kernel(self):
        parsed = parse_file(str(self.lib))
        kernel = parsed.by_name("decode")
        self.assertEqual(kernel.end_line, 9)
        self.assertEqual(kernel_buffer_access(kernel), {"arg": {"read"}})
        self.assertEqual(parsed.by_name("later").line, 10)
        self.assertEqual(kernel.statements[-1].op, "scf.yield")

    def test_registry_and_containment(self):
        path = self.root.parent / "projects.json"
        root = str(self.root)
        registry = projects.Registry(path)
        registry.add(root)
        registry.add(root)
        self.assertEqual(projects.Registry(path).roots, (root,))
        external = self.root.parent / "outside.loom"
        external.write_text(LIBRARY)
        (self.root / "escape.loom").symlink_to(external)
        (self.root / "up").symlink_to(self.root.parent)
        self.assertNotIn("escape.loom", self.project().by_rel)
        listing = projects.directories(root, registry.roots, False)
        self.assertEqual(listing["parent"], "")
        self.assertEqual([f["name"] for f in listing["folders"]], ["program"])
        with self.assertRaises(ValueError):
            projects.directories(root + "/up", registry.roots, False)
        with self.assertRaises(ValueError):
            registry.add("/./")
        self.assertEqual(projects.directories(root, [], True)["current"]["modelId"], "test/model")

    def test_bad_card_falls_back_to_sources(self):
        self.manifest.write_text("{")
        listing = self.project().listing()
        self.assertIn("model.json", listing["warning"])
        self.assertEqual(len(listing["files"]), 3)

    @unittest.skipUnless((NEMO / "program/nc_epoch.loom").exists(), "NemoChonk release unavailable")
    def test_nemochonk(self):
        project = projects.Project(str(NEMO), projects.files(str(NEMO)))
        source = str(NEMO / "program/nc_epoch.loom")
        self.assertEqual(project.entry, dict(file=source, command="nc_epoch"))
        links = project.links(source)
        self.assertEqual(links["kernel:nc_packet_decode"][0]["rel"], "program/kernel/nc_packet.loom")
        for kernel in parse_file(source).kernels():
            if kernel.line == kernel.end_line:
                self.assertEqual(len(links.get("kernel:" + kernel.name, [])), 1, kernel.name)


if __name__ == "__main__":
    unittest.main()
