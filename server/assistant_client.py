"""Private, long-running MCP listener for agents that answer via stdin/stdout."""
import argparse
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import re
import sys
import time

from mcp_server import DEFAULT_TOKEN, LOOPBACK, PROTOCOLS, token_file


class Session:
    def __init__(self, port, bearer, profile):
        self.port = port
        self.headers = {"Authorization": "Bearer " + bearer, "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream", "X-Studio-Assistant-Key": profile}
        self.serial = 0

    def request(self, method, params=None):
        self.serial += 1
        data = dict(jsonrpc="2.0", method=method, params=params or {})
        if not method.startswith("notifications/"):
            data["id"] = self.serial
        conn = HTTPConnection(LOOPBACK, self.port, timeout=70)
        try:
            conn.request("POST" if method else "DELETE", "/mcp",
                         json.dumps(data) if method else None, self.headers)
            response = conn.getresponse()
            raw = response.read()
            if response.status == 404:
                raise ConnectionError("MCP session expired")
            if response.status not in (200, 202, 204):
                raise ValueError(f"MCP returned HTTP {response.status}")
            if not raw:
                return
            result = json.loads(raw)
            if "error" in result:
                raise ValueError(result["error"]["message"])
            if method == "initialize":
                self.headers["Mcp-Session-Id"] = response.headers["Mcp-Session-Id"]
                self.headers["MCP-Protocol-Version"] = result["result"]["protocolVersion"]
            return result["result"]
        finally:
            conn.close()

    def call(self, name, **args):
        result = self.request("tools/call", dict(name=name, arguments=args))
        if result["isError"]:
            raise ValueError(result["content"][0]["text"])
        return result["structuredContent"]


def listen(client, name, pair):
    client.request("initialize", dict(protocolVersion=PROTOCOLS[-1], capabilities={},
                                      clientInfo=dict(name=name, version="1")))
    client.request("notifications/initialized")
    grant = client.call("assistant_pair")
    if not grant.get("resumable"):
        raise ValueError("Update the Studio server to use resumable pairing.")
    if pair or not grant["paired"]:
        print(json.dumps(dict(code=grant["code"], expiresInSeconds=grant["expiresInSeconds"])), flush=True)
    while True:
        print('{"status":"listening"}', flush=True)
        while True:
            turn = client.call("assistant_listen", seconds=40, manual=True)
            if turn.get("status") != "idle":
                break
        if "request" not in turn:
            return
        print(json.dumps(turn, ensure_ascii=False), flush=True)
        for line in sys.stdin:
            try:
                reply = json.loads(line)["reply"]
                if not isinstance(reply, str) or not reply.strip() or len(reply) > 65536:
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                print('Send one JSON line with a nonempty "reply" string.', file=sys.stderr)
                continue
            try:
                result = client.call("assistant_reply", request=turn["request"], reply=reply)
                print(json.dumps(result), flush=True)
            except ValueError as exc:
                print(json.dumps(dict(delivered=False, error=str(exc))), flush=True)
            break
        else:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="Unique, stable assistant name on this host")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--mcp-token-file", type=Path, default=DEFAULT_TOKEN)
    parser.add_argument("--pair", action="store_true", help="Show a new code even if a browser is paired")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", args.name):
        parser.error("Use letters, digits, underscores or hyphens for the assistant name")
    profile = token_file(args.mcp_token_file.parent / "assistants" / (args.name + ".key"))
    if not args.mcp_token_file.is_file():
        parser.error("Start Studio with the HTTP MCP bridge first")
    delay = 1
    while True:
        client = Session(args.port, token_file(args.mcp_token_file), profile)
        try:
            listen(client, args.name, args.pair)
            return
        except (OSError, HTTPException) as exc:
            print(f"Studio disconnected ({exc}). Retrying in {delay}s.", file=sys.stderr)
        finally:
            if "Mcp-Session-Id" in client.headers:
                try:
                    client.request("")
                except (OSError, HTTPException, ValueError):
                    pass
        time.sleep(delay)
        delay = min(15, delay * 2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except ValueError as exc:
        sys.exit(str(exc))
