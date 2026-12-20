"""Offline unit tests. Use --sdk for the optional loopback integration test."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import mcp_server as mcp  # noqa: E402

FILE = "/models/foo.loom"
KERNEL = {"file": FILE, "name": "mv"}
PAIR = {"file": FILE, "command": "advance", "nodeIds": ["n123"], "variant": "v1"}


def rpc(method, **params):
    return {"jsonrpc": "2.0", "id": 0, "method": method, "params": params}


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.bridge = mcp.Bridge()
        self.bridge.request = Mock()

    def call(self, tool, **args):
        return self.bridge.rpc(json.dumps(rpc("tools/call", name=tool, arguments=args)))["result"]

    def test_stdio_handshake(self):
        messages = [rpc("initialize", protocolVersion="2025-06-18"),
                    {"jsonrpc": "2.0", "method": "notifications/initialized"},
                    rpc("tools/list"), rpc("ping")]
        stdio = subprocess.run([sys.executable, mcp.__file__, "--read-only"], capture_output=True,
                               input="".join(json.dumps(msg)+"\n" for msg in messages),
                               check=True, text=True, timeout=15)
        init, catalog, ping = map(json.loads, stdio.stdout.splitlines())
        self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
        tools = {t["name"] for t in catalog["result"]["tools"]}
        self.assertTrue({"workspace", "generation", "variant_preview", "dispatch"} <= tools)
        self.assertFalse({"variant_save", "benchmark_run", "variant_compare"} & tools)
        self.assertEqual(ping, {"jsonrpc": "2.0", "id": 0, "result": {}})

    def test_errors_do_not_call_studio(self):
        self.assertEqual(self.bridge.rpc("{")["error"]["code"], -32700)
        self.assertEqual(self.bridge.rpc("null")["error"]["code"], -32600)
        bad = [("files", {}), ("files", {"root": "/", "host": "example.org"}),
               ("source_read", {"file": "secret", "count": 1}),
               ("variant_save", KERNEL), ("variant_save", dict(KERNEL, hash="a", source="x", settings={})),
               ("dispatch", dict(PAIR, tokens=-1)), ("variant_compare", dict(PAIR, run="true")),
               ("variant_compare", dict(PAIR, nodeIds=["n1", "n2"])),
               ("variant_compare", dict(PAIR, run=True, gpuGrant="not-used")),
               ("variant_preview", dict(KERNEL, scope="transformation")),
               ("benchmark_prepare", dict(PAIR, name="..", mode="capture")),
               ("assistant_context", {"file": FILE, "sourceRange": [3, 2500]})]
        for name, args in bad:
            with self.subTest(tool=name, args=args):
                self.assertTrue(self.call(name, **args)["isError"])
        self.bridge.request.assert_not_called()

    def test_gpu_requires_flag_and_grant(self):
        self.assertNotIn("benchmark_run", self.bridge.tools)
        self.bridge = mcp.Bridge(allow_gpu=True)
        self.bridge.request = Mock(return_value={"status": "verified"})
        self.assertTrue(self.call("variant_compare", **PAIR, run=True)["isError"])
        self.assertTrue(self.call("benchmark_run", suite="example", mode="verify")["isError"])
        self.bridge.request.assert_not_called()
        result = self.call("variant_compare", **PAIR, run=True, gpuGrant="caller-held")
        self.assertFalse(result["isError"])
        self.bridge.request.assert_called_once_with("variant/compare", dict(PAIR, run=True), True, True)

    def test_summary_kernels_and_dispatch(self):
        self.bridge.request.return_value = {"kernelFamilies": [], "commands": [], "layerMarkers": [],
                                            "kernelMetadata": {"mv": {"parameters": {"TG": 4}}}}
        summary = self.call("program_query", file=FILE, dataset="kernels")
        self.assertEqual(summary["structuredContent"]["rows"], [{"name": "mv", "parameters": {"TG": 4}}])
        self.assertEqual(json.loads(summary["content"][0]["text"]), summary["structuredContent"])
        self.bridge.request.return_value = {"counts": {"active": 3}, "sites": [
            {"state": "active", "kernel": "mv1"}, {"state": "inactive", "kernel": "mv2"},
            {"state": "active", "kernel": "mv3"}, {"state": "active", "kernel": "gemm"}]}
        result = self.call("dispatch", file=FILE, command="warm", tokens=3, state="active",
                           config={"spans": 2}, limit=1, query="MV")["structuredContent"]
        self.assertEqual((result["total"], result["nextOffset"], result["rows"][0]["kernel"]), (2, 1, "mv1"))
        self.bridge.request.assert_called_with("dispatch", {"file": FILE, "command": "warm",
                                                          "tokens": 3, "config": '{"spans": 2}'}, False)

    def test_generation_and_selection(self):
        self.bridge.request.side_effect = [
            {"source": "raw", "hash": "h", "sites": [{"id": "n1"}], "diff": "delta"},
            {"file": FILE, "kernel": "mv", "tokens": 3, "ignored": True},
            {"kernel": {"source": "raw"}, "measurements": [42]}]
        info = self.call("generation", **KERNEL)["structuredContent"]
        self.assertTrue(info["hasDiff"])
        self.assertEqual(info["sitesCount"], 1)
        self.assertNotIn("source", info)
        ctx = self.call("assistant_context", tokens=2)["structuredContent"]
        self.bridge.request.assert_called_with("assistant/context", {"file": FILE, "kernel": "mv", "tokens": 2}, True)
        self.assertEqual(ctx, {"kernel": {}, "measurements": [42]})

    def test_source_paging_and_save_hashes(self):
        self.bridge.request.return_value = {"lines": []}
        self.call("source_read", file=FILE, start=10, count=3)
        self.bridge.request.assert_called_with("source", {"file": FILE, "start": 10, "end": 12}, False)
        self.bridge.request.return_value = {"source": "candidate", "related": {}, "id": "id"}
        args = dict(KERNEL, hash="h", sourceHash="s", fileHash="f", settings={"R": 8})
        self.assertEqual(self.call("variant_save", **args)["structuredContent"], {"id": "id"})
        self.bridge.request.assert_called_with("variant/save", args, True, False)

    def test_local_request_boundary(self):
        with patch.object(mcp, "HTTPConnection") as ctor:
            conn = ctor.return_value
            conn.getresponse.return_value.status = 400
            conn.getresponse.return_value.read.return_value = json.dumps({"error": "Bad path\nstack..."}).encode()
            self.bridge = mcp.Bridge(8787)
            result = self.call("files", root="/data?a=b")
            ctor.assert_called_with("127.0.0.1", 8787, timeout=90)
            self.assertEqual(conn.request.call_args.args[1], "/api/files?root=%2Fdata%3Fa%3Db")
            self.assertTrue(result["isError"])
            self.assertEqual(result["content"][0]["text"], "Bad path")
            conn.close.assert_called_once()

    def test_http_assistant_idle_and_reconnect(self):
        import time
        start = time.monotonic()
        sid, peer = self.bridge.http_session(None, {})
        other, _ = self.bridge.http_session(None, {})
        peer.tool("assistant_pair", {}, 5, None)
        with patch("mcp_server.time.monotonic", return_value=start+601):
            self.assertIs(self.bridge.http_session(sid)[1], peer)
            self.assertIsNone(self.bridge.http_session(other)[1])
        with patch("mcp_server.time.monotonic", return_value=start+10*3600):
            self.assertIsNone(self.bridge.http_session(sid)[1])
        first, _ = self.bridge.http_session(None, {}, profile="d"*64)
        second, _ = self.bridge.http_session(None, {}, profile="d"*64)
        self.assertNotEqual(first, second)
        self.assertIsNone(self.bridge.http_session(first)[1])

    def test_http_authentication(self):
        def send(token=b"Bearer test", host=b"localhost:9876", extra=b""):
            body = json.dumps(rpc("ping")).encode()
            wire = b"POST /mcp HTTP/1.1\r\nHost: " + host + b"\r\nAuthorization: " + token + b"\r\n" + extra
            wire += b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body
            request = Mock()
            request.makefile.return_value = BytesIO(wire)
            server = Mock(server_port=9876, bearer=b"Bearer test", bridge=self.bridge)
            with patch.object(mcp.MCPHandler, "log_message"):
                mcp.MCPHandler(request, ("127.0.0.1", 8777), server)
            return int(request.sendall.call_args_list[0].args[0].split()[1])
        self.assertEqual(send(), 200)
        self.assertEqual(send(token=b"Bearer wrong"), 401)
        self.assertEqual(send(host=b"example.com"), 403)
        self.assertEqual(send(extra=b"Origin: https://example.com\r\n"), 403)


def sdk_check():
    """Run the actual app against Qwen on ephemeral ports with isolated output."""
    import asyncio
    import contextlib
    import hashlib
    import os
    import tempfile
    import threading
    import httpx
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from mcp.client.streamable_http import streamable_http_client
    import app

    @contextlib.contextmanager
    def serve(handler):
        with mcp.ThreadingHTTPServer((mcp.LOOPBACK, 0), handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield server
            finally:
                server.shutdown()
                thread.join()

    async def verify(streams, mode):
        async with ClientSession(*streams[:2]) as session:
            async def call(tool, **params):
                result = await session.call_tool(tool, params)
                assert not result.isError, (tool, result.content)
                assert result.structuredContent == json.loads(result.content[0].text)
                return result.structuredContent

            init = await session.initialize()
            tools = (await session.list_tools()).tools
            assert init.serverInfo.name == "loom-studio" and len(tools) == len(mcp.Bridge().tools)
            assert (await call("packages"))["rows"]
            assert (await call("files", root=str(package), query="llm.loom"))["rows"]
            if nemo.is_dir():
                listing = await call("files", root=str(nemo))
                assert listing["entry"]["command"] == "nc_epoch"
                target = dict(root=str(nemo), file=listing["entry"]["file"])
                definitions = await call("program_query", **target, dataset="definitions",
                                         query="kernel:nc_packet_decode")
                assert definitions["rows"][0]["rel"] == "program/kernel/nc_packet.loom"
                nodes = await call("command_graph", **target, command="nc_epoch", query="nc_packet_decode")
                assert nodes["rows"][0]["callee"] == "nc_packet_decode"
                name = "nc_relu_sqr_clamp16_inplace"
                rows = await call("program_query", **target, dataset="definitions", query=name)
                kernel = dict(root=str(nemo), file=rows["rows"][0]["file"], name=name)
                sites = await call("generation", **kernel, dataset="sites", query="nc_epoch.loom")
                site = sites["rows"][0]
                args = dict(command=site["command"], nodeIds=[site["id"]], tokens=4,
                            params={name + ".cols": 4096})
                suite = await call("benchmark_prepare", **target, **args, mode="capture", name="linked")
                assert not suite["issues"] and suite["linked"]["sources"][name] == kernel["file"]
                assert "moduleSource" not in suite
                sweep = await call("roofline_prepare", **target, command=site["command"],
                                   nodeIds=[site["id"]], params=args["params"],
                                   config={"nc.linear_mode": 0, "nc.decode_mode": 0},
                                   workloads=[{"tokens": 1}, {"tokens": 4}])
                assert sweep["id"] and [r["bytes"] for r in sweep["rows"]] == [32768, 131072]
                assert "rows" in await call("roofline_history", file=target["file"])
                print(mode, "NemoChonk roofline preparation and history passed")
                original = await call("generation", **kernel, dataset="source")
                saved = await call("variant_save", file=kernel["file"], name=name, hash=original["hash"],
                                   source=original["source"].replace("  kernel.return", "  // Trial\n  kernel.return"))
                pair = await call("variant_compare", root=str(nemo), file=kernel["file"], caller=site["file"],
                                  **args, variant=saved["id"])
                assert pair["status"] == "prepared" and pair["caller"] == site["file"]
                print(mode, "NemoChonk module and saved library variant prepared")
            key = dict(file=str(loom), name="g_mv_q4_k_k5120_t4_q8")
            summary = await call("program_query", file=str(loom))
            assert summary["kernelCount"] == 148  # includes the compact }kernel.def @native_publish
            assert (await call("kernel_graph", **key, query="dot products"))["rows"]
            info = await call("generation", **key)
            assert info["status"] == "verified" and info["parameters"]["TG"] == 4
            command = "llm_dflash_warm"
            launches = await call("dispatch", **key, command=command, tokens=4, state="active")
            node = launches["rows"][0]["id"]
            context = await call("assistant_context", file=str(loom), kernel=key["name"],
                                 command=command, tokens=4, nodeIds=[node])
            assert context["kernel"]["name"] == key["name"]
            edits = dict(**key, hash=info["hash"], fileHash=info["fileHash"], settings={"R": 8})
            preview = await call("variant_preview", **edits)
            assert preview["diff"] and preview["settings"]["R"] == 8
            saved = await call("variant_save", **edits, sourceHash=preview["sourceHash"])
            variant = saved["id"]
            read = await call("variant_read", file=str(loom), id=variant)
            assert hashlib.sha256(read["source"].encode()).hexdigest() == preview["sourceHash"]
            graph = await call("kernel_graph", **key, variant=variant, dataset="nodes", query="rows_per")
            assert any("index.constant 8" in row["text"] for row in graph["rows"])
            pair = await call("variant_compare", file=str(loom), variant=variant, command=command,
                              tokens=4, nodeIds=[node])
            assert pair["status"] == "prepared" and pair["outputs"]
            history = await call("comparisons", **key, variant=variant)
            assert history["rows"][0]["id"] == pair["id"]
            assert hashlib.sha256(loom.read_bytes()).hexdigest() == info["fileHash"]
            print(mode, init.protocolVersion, len(tools), "tools, paired comparison prepared, original intact")

    async def assistant_check(streams, mode, sampling):
        from mcp import types
        async def sample(ctx, params):
            assert params.messages[0].content.text == "Earlier"
            prompt = params.messages[-1].content.text
            assert prompt.count("Which rows?") == 1
            assert '"R": 16' in prompt and "g_mv_q4_k_k5120_t4_q8" in prompt
            return types.CreateMessageResult(role="assistant", model="fixture",
                content=types.TextContent(type="text", text="Sixteen rows."))

        async with ClientSession(*streams[:2], sampling_callback=sample if sampling else None,
                                 client_info=types.Implementation(name="Test client", version="1")) as session:
            await session.initialize()
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{studio.server_port}/api/assistant/",
                                         trust_env=False) as browser:
                async def clients():
                    return (await browser.get("clients")).json()["clients"]
                client, = await clients()
                assert client["sampling"] == sampling and client["name"] == "Test client"
                wait = asyncio.create_task(session.call_tool("assistant_listen", {"seconds": 8}))
                for _ in range(50):
                    if (await clients())[0]["listening"]:
                        break
                    await asyncio.sleep(.05)
                else:
                    raise AssertionError("Listener never registered")
                ticket = (await browser.post("chat", json=dict(client=client["id"], message="Which rows?",
                    context=dict(file=str(loom), kernel="g_mv_q4_k_k5120_t4_q8"),
                    history=[dict(role="user",content="Earlier"),dict(role="assistant",content="Hello")]))).json()
                assert "ticket" in ticket, ticket
                result = await asyncio.wait_for(wait, 12)
                assert not result.isError, result
                if not sampling:
                    turn = result.structuredContent
                    assert turn["question"] == "Which rows?" and turn["context"]["generation"]["parameters"]["R"] == 16
                    result = await session.call_tool("assistant_reply", {"request": turn["request"],
                                                                         "reply": "Sixteen rows."})
                assert result.structuredContent["delivered"]
                answer = (await browser.post("turn", json=ticket)).json()
                assert answer["state"] == "answered" and answer["reply"] == "Sixteen rows."
                if sampling:
                    assert answer["model"] == "fixture"
                print(mode, "sampling" if sampling else "tool reply", "passed")

    async def continuous_check(streams, mode):
        from mcp import types
        async def sample(ctx, params):
            return types.CreateMessageResult(role="assistant", model="fixture",
                content=types.TextContent(type="text", text=params.messages[-1].content.text.splitlines()[-1]))
        async with ClientSession(*streams[:2], sampling_callback=sample) as session:
            await session.initialize()
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{studio.server_port}/api/assistant/",
                                         trust_env=False) as browser:
                client, = (await browser.get("clients")).json()["clients"]
                wait = asyncio.create_task(session.call_tool("assistant_listen",
                                                             {"seconds": 3, "continuous": True}))
                for message in ("First", "Second"):
                    ticket = (await browser.post("chat", json=dict(client=client["id"], message=message))).json()
                    for _ in range(50):
                        turn = (await browser.post("turn", json=ticket)).json()
                        if turn.get("state") == "answered":
                            break
                        await asyncio.sleep(.04)
                    assert turn.get("reply") == message, turn
                result = await asyncio.wait_for(wait, 6)
                assert result.structuredContent == {"status":"idle", "answered":2}, result
                print(mode, "two questions in a single sampling call passed")

    async def check(studio, http):
        proc = StdioServerParameters(command=sys.executable,
                    args=[mcp.__file__, "--studio-port", str(studio.server_port)],
                    env={"TMPDIR": scratch, "PYTHONDONTWRITEBYTECODE": "1"})
        async with stdio_client(proc) as streams:
            await verify(streams, "stdio")
        for sampling in (False, True):
            async with stdio_client(proc) as streams:
                await assistant_check(streams, "stdio", sampling)
        async with stdio_client(proc) as streams:
            await continuous_check(streams, "stdio")
        http.bridge = mcp.Bridge(studio.server_port)
        path = Path(scratch) / "token"
        token = mcp.token_file(path)
        assert path.stat().st_mode & 0o777 == 0o600 and token == mcp.token_file(path)
        http.bearer = f"Bearer {token}".encode()
        url = f"http://127.0.0.1:{http.server_port}/mcp"
        async with httpx.AsyncClient(trust_env=False, timeout=90) as client:
            assert (await client.post(url, json=rpc("ping"))).status_code == 401
            client.headers["Authorization"] = f"Bearer {token}"
            async with streamable_http_client(url, http_client=client) as streams:
                await verify(streams, "Streamable HTTP")
            for sampling in (False, True):
                async with streamable_http_client(url, http_client=client) as streams:
                    await assistant_check(streams, "HTTP", sampling)
            async with streamable_http_client(url, http_client=client) as streams:
                await continuous_check(streams, "HTTP")
            assert not app.QUESTIONS.status(None)["clients"]

    from studio_fixtures import NEMO, QWEN
    package = QWEN.parents[1]
    nemo = NEMO
    loom = package / "program/llm.loom"
    base = ROOT / ".synagent/scratch/gen-studio/mcp"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as scratch:
        os.environ["TMPDIR"] = scratch
        app.ALLOWED_ROOTS = [str(package), str(nemo)]
        app.PROJECTS = app.projects.Registry(Path(scratch) / "projects.json")
        app.VAR_DIR = scratch
        with serve(app.Handler) as studio, serve(mcp.MCPHandler) as http:
            asyncio.run(check(studio, http))


if __name__ == "__main__":
    if sys.argv[1:] == ["--sdk"]:
        sdk_check()
    else:
        unittest.main()
