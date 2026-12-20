"""Tests for graph semantics: folding, flow edges, select/parallel groups.
Run: python3 tests/test_graph.py"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))

from graph import FileCache, command_graph, kernel_graph, file_summary  # noqa: E402

from studio_fixtures import QWEN
MODEL = str(QWEN)


def exclusive(a, b):
    for x, y in zip(a, b):
        if x == y:
            continue
        return x == f"else({y})" or y == f"else({x})"
    return False


@unittest.skipUnless(QWEN.is_file(), "Needs the Qwen hybrid program")
class GraphTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fc = FileCache()
        cls.pf = cls.fc.get(MODEL)
        cls.g = command_graph(cls.pf, "llm_advance",
                              cls.fc.access_cache(MODEL))
        cls.nb = {n["id"]: n for n in cls.g["nodes"]}


class TestFolding(GraphTestBase):
    def test_nodes_are_launches_only(self):
        kinds = {n["kind"] for n in self.g["nodes"]}
        self.assertLessEqual(kinds, {"launch", "command"})
        self.assertIn("launch", kinds)

    def test_edges_are_flow_only(self):
        kinds = {e["kind"] for e in self.g["edges"]}
        self.assertEqual(kinds, {"flow"})

    def test_annotations_folded_onto_nodes(self):
        # every node carries reads/writes/gridDesc annotations
        for n in self.g["nodes"]:
            self.assertIn("reads", n)
            self.assertIn("writes", n)
            self.assertIn("gridDesc", n)
        # at least some nodes have resolved weight reads and grid values
        with_weights = [n for n in self.g["nodes"] if n["weights"]]
        self.assertTrue(len(with_weights) > 100)
        with_grid = [n for n in self.g["nodes"]
                     if any(not g.startswith("%") for g in n["gridDesc"])]
        self.assertTrue(len(with_grid) > 100)

    def test_flow_edge_labels_are_buffer_names(self):
        labels = {e["label"] for e in self.g["edges"]}
        self.assertTrue(len(labels) > 10)
        self.assertIn("h16", labels)


class TestLocalLevels(GraphTestBase):
    def test_levels_are_per_cluster_local(self):
        # global depth of layer 63 is ~900; local must be small
        c = [c for c in self.g["clusters"] if c["label"] == "layer 63"][0]
        lvs = [self.nb[i]["level"] for i in c["nodeIds"]]
        self.assertLess(max(lvs), 40)
        self.assertGreaterEqual(min(lvs), 0)

    def test_same_level_implies_no_intra_cluster_path(self):
        # spot check: for a sample of same-level pairs in one cluster,
        # no flow edge connects them directly
        c = [c for c in self.g["clusters"]
             if c["label"].startswith("layer 0")][0]
        ids = set(c["nodeIds"])
        by_level = {}
        for i in c["nodeIds"]:
            by_level.setdefault(self.nb[i]["level"], []).append(i)
        edge_pairs = {(e["from"], e["to"]) for e in self.g["edges"]}
        checked = 0
        for lv, members in by_level.items():
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a, b = members[i], members[j]
                    self.assertNotIn((a, b), edge_pairs)
                    self.assertNotIn((b, a), edge_pairs)
                    checked += 1
                    if checked > 500:
                        return
        self.assertGreater(checked, 0)


class TestGroups(GraphTestBase):
    def test_select_members_pairwise_exclusive(self):
        selects = [g for g in self.g["groups"] if g["kind"] == "select"]
        self.assertTrue(len(selects) > 100)
        checked = 0
        for g in selects[:80]:
            members = [self.nb[i] for i in g["nodeIds"]]
            self.assertGreaterEqual(len(members), 2)
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a, b = members[i], members[j]
                    self.assertTrue(
                        exclusive(a["regionIds"], b["regionIds"]),
                        f"select group {g['id']}: {a['label']} vs "
                        f"{b['label']} not exclusive")
                    checked += 1
        self.assertGreater(checked, 100)

    def test_parallel_units_coexecutable(self):
        parallels = [g for g in self.g["groups"] if g["kind"] == "parallel"]
        self.assertTrue(len(parallels) > 50)
        group_by_id = {g["id"]: g for g in self.g["groups"]}
        checked = 0
        for g in parallels[:60]:
            units = []
            for u in g["units"]:
                if u["kind"] == "node":
                    units.append([self.nb[u["nodeId"]]])
                else:
                    units.append([self.nb[i] for i in
                                  group_by_id[u["groupId"]]["nodeIds"]])
            self.assertGreaterEqual(len(units), 2)
            for i in range(len(units)):
                for j in range(i + 1, len(units)):
                    for a in units[i]:
                        for b in units[j]:
                            self.assertFalse(
                                exclusive(a["regionIds"], b["regionIds"]),
                                f"parallel group {g['id']}: exclusive pair")
                            checked += 1
        self.assertGreater(checked, 100)

    def test_parallel_members_share_level(self):
        group_by_id = {g["id"]: g for g in self.g["groups"]}
        for g in self.g["groups"]:
            if g["kind"] != "parallel":
                continue
            lvs = set()
            for u in g["units"]:
                if u["kind"] == "node":
                    lvs.add(self.nb[u["nodeId"]]["level"])
                else:
                    for i in group_by_id[u["groupId"]]["nodeIds"]:
                        lvs.add(self.nb[i]["level"])
            self.assertEqual(len(lvs), 1,
                             f"parallel group {g['id']} spans levels {lvs}")

    def test_no_flow_edge_within_select_group(self):
        edge_pairs = {(e["from"], e["to"]) for e in self.g["edges"]}
        for g in self.g["groups"]:
            if g["kind"] != "select":
                continue
            ids = g["nodeIds"]
            for i in range(len(ids)):
                for j in range(len(ids)):
                    if i != j:
                        self.assertNotIn((ids[i], ids[j]), edge_pairs)


@unittest.skipUnless(QWEN.is_file(), "Needs the Qwen hybrid program")
class TestKernelGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fc = FileCache()
        cls.pf = cls.fc.get(MODEL)

    def test_kernel_graph_structure(self):
        kg = kernel_graph(self.pf, "g_quant_q8")
        self.assertEqual(kg["kernel"], "g_quant_q8")
        self.assertTrue(kg["stats"]["nodeCount"] > 20)
        self.assertEqual(kg["bufferAccess"].get("x"), ["read"])
        self.assertEqual(kg["bufferAccess"].get("xq"), ["write"])
        # every edge endpoint exists
        ids = {n["id"] for n in kg["nodes"]}
        for e in kg["edges"]:
            self.assertIn(e["from"], ids)
            self.assertIn(e["to"], ids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
