"""The first project should work without model files or a Loom installation."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from analysis import dispatch
from ir_parser import parse_file
import projects


class PulseTests(unittest.TestCase):
    def test_launches(self):
        path = str(ROOT / "examples/pulse")
        project = projects.Project(path, projects.files(path))
        self.assertEqual(project.entry["command"], "pulse")
        pf = parse_file(project.entry["file"])
        self.assertEqual(pf.warnings, [])
        for tokens, expected in [(1, "square_single"), (4, "square_batch")]:
            sites = dispatch(pf, "pulse", tokens)["sites"]
            self.assertEqual([s["kernel"] for s in sites if s["state"] == "active"],
                             ["gain", expected, "mix"])
            self.assertTrue(all(pf.by_name(s["kernel"]) for s in sites))
