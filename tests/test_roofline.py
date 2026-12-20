"""Workload planning and roofline arithmetic. All device responses are fixtures."""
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
import mcp_server
import projects
import roofline

from studio_fixtures import NEMO
RELU = "nc_relu_sqr_clamp16_inplace"
RATES = dict(dispatchNs=1000, bandwidthGBs=200, fp32TFLOPs=10)


class RooflineTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / ".synagent/scratch/roofline"
        scratch.mkdir(parents=True, exist_ok=True)
        session = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(session.cleanup)
        self.root = Path(session.name)
        self.var = self.root / "var"
        staged = patch.object(roofline, "SCRATCH", self.root)
        staged.start()
        self.addCleanup(staged.stop)

    def test_units_and_bounds(self):
        for byte_count, flops, bound, floor in [(100, 100000, "Dispatch", 1000),
                (400000, 100000, "Memory", 2000), (200, 30000000, "FP32", 3000)]:
            m = roofline.estimate(4000, byte_count, flops, RATES)
            self.assertEqual((m["bound"], m["floorNs"]), (bound, floor))
            self.assertEqual(m["potential"], 4000/floor)
            self.assertEqual(m["efficiency"], floor/4000)
            self.assertEqual(m["gapNs"], 4000-floor)
            self.assertEqual(m["effectiveGBs"], byte_count/4000)
            self.assertEqual(m["effectiveTFLOPs"], flops/4e6)
        self.assertNotIn("potential", roofline.estimate(4000, None, None, RATES))
        above = roofline.estimate(1200, 500000, None, RATES)
        self.assertTrue(above["aboveReference"] and above["partial"])
        self.assertNotIn("potential", above)

    def test_traffic(self):
        a = dict(kind="buffer", minimum=4000, bytes=10000, access=["write","read"])
        self.assertEqual(roofline.traffic([a]), 8000)
        self.assertIsNone(roofline.traffic([a, dict(a, minimum=0)]))
        self.assertIsNone(roofline.traffic([dict(a, access=["unknown"])]))

    def test_authored_configuration(self):
        it = dict(benchmark="example", configuration_ordinal=2, trial_ordinal=0,
                  measurement=dict(operation_timing_ns=dict(p50=7000, mean=7300, count=20),
                          physical_dispatches_per_logical_operation=5, timing_interpretation={}))
        r = roofline._result(dict(id="authored", label="suite"), it, RATES,
                             {"example/2": {"bytes": 600000}})
        self.assertEqual(r["model"]["floorNs"], 3000)
        self.assertEqual(r["dispatches"], 5)
        self.assertIsNone(r["replayP50Ns"])

    def test_reject_unchecked_or_wrong_policy(self):
        item = dict(measurement=dict(logical_operations_per_batch=4, operation_timing_ns=dict(p50=70),
            timing_interpretation=dict(score="operation_timing_ns",score_time_domain="host_wall")),
            policy=dict(measure="dispatch_complete"), correctness=dict(state="passed"))
        report = dict(passed=True,timings=[{}],benchReport=dict(work_items=[item]))
        self.assertEqual(list(roofline._items(report,4)),[item])
        with self.assertRaises(ValueError):
            list(roofline._items(report,16))
        item["correctness"]["state"]="unchecked"
        with self.assertRaises(ValueError):
            list(roofline._items(report,4))

    def test_mcp_permissions(self):
        bridge = mcp_server.Bridge(read_only=True)
        self.assertTrue({"roofline_result","roofline_history"} <= set(bridge.tools))
        self.assertNotIn("roofline_prepare",bridge.tools)
        self.assertNotIn("roofline_run",mcp_server.Bridge().tools)
        bridge=mcp_server.Bridge(allow_gpu=True)
        with patch.object(bridge,"request",return_value={}) as request:
            with self.assertRaises(ValueError):
                bridge.call("roofline_run",dict(id="f"*32))
            request.assert_not_called()
            bridge.call("roofline_run",dict(id="f"*32,gpuGrant="grant"))
            request.assert_called_once_with("roofline/run",dict(id="f"*32),True,True)

    def test_path_and_failed_run(self):
        with self.assertRaises(ValueError):
            roofline.read(self.var,"../result")
        ident="f"*32
        folder=self.root/ident
        folder.mkdir()
        (folder/"plan.json").write_text(json.dumps(dict(id=ident,rows=[],file="example",batch=8)))
        with self.assertRaises(ValueError):
            roofline.run(self.var,ident,{"unknown":{"bytes":10}})
        with patch.object(roofline,"_calibrate",side_effect=ValueError("reference failure")):
            r=roofline.run(self.var,ident)
        self.assertEqual(r["status"],"failed")
        self.assertEqual(r["measurements"],[])
        self.assertEqual(roofline.read(self.var,ident),r)
        self.assertEqual(roofline.history(self.var,"example")[0]["id"],ident)
        with self.assertRaises(ValueError):
            roofline.run(self.var,ident)

    @unittest.skipUnless((NEMO/"program/nc_epoch.loom").is_file() and Path(bench.LOOM_LINK).is_file(),
                         "Requires local NemoChonk and SDK linker")
    def test_nemo_guard_and_shape(self):
        file = str(NEMO / "program/nc_epoch.loom")
        project = projects.Project(str(NEMO),projects.files(str(NEMO)))
        cache = FileCache()
        command = "nc_lin_q8_0_relu2_f16"
        site = next(s for s in cache.get(file).by_name(command).statements if s.callee==RELU)
        body=dict(command=command, file=file, nodeIds=[f"n{site.index}"], params={RELU+".cols":4096},
                  workloads=[dict(tokens=1),dict(tokens=4),dict(tokens=16, config={"nc.decode_mode":1})])
        unknown=roofline.prepare(body,cache,project)
        self.assertTrue(unknown["issues"])
        self.assertNotIn("id", unknown)
        self.assertEqual(roofline.prepare(dict(body,isolated=True),cache,project)["rows"][0]["state"],"isolated")
        body.update(config={"nc.decode_mode":0,"nc.linear_mode":0})
        plan=roofline.prepare(body,cache,project)
        self.assertEqual(plan["issues"],[])
        first,second,third=plan["rows"]
        self.assertEqual((first["bytes"],second["bytes"]),(32768,131072))
        self.assertEqual(third["state"],"inactive")
        self.assertNotIn("digest",third)
        self.assertNotEqual(first["digest"],second["digest"])
        self.assertTrue((self.root/plan["id"]/"bench"/first["id"]/"verify.loom").exists())
        with self.assertRaises(ValueError):
            roofline.prepare(dict(body,batch=0),cache,project)
        with self.assertRaises(ValueError):
            roofline.prepare(dict(body,workloads=[dict(tokens=1)]*33),cache,project)
