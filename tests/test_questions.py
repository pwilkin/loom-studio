"""Client isolation and question lifecycle. No model or network required."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import assistant
from mcp_questions import Connection
from questions import Questions


class BrokerTests(unittest.TestCase):
    def setUp(self):
        self.q = Questions()
        self.a, self.b = "a"*32, "b"*32
        self.prompt = dict(question="Which kernel?", context={"kernel": "example"}, history=[])
        for key in (self.a, self.b):
            self.bridge(key, "touch")
        self.first, self.second = [c["id"] for c in self.q.status(None)["clients"]]

    def bridge(self, key, action, **data):
        return self.q.bridge(dict(key=key, action=action, name="Same name", transport="HTTP",
                                  sampling=False, **data))

    def test_isolation_and_single_delivery(self):
        ticket = self.q.ask(None, self.first, self.prompt)["ticket"]
        with self.assertRaises(ValueError):
            self.q.ask(None, self.first, self.prompt)
        self.assertEqual(self.bridge(self.b, "listen", seconds=0)["state"], "waiting")
        turn = self.bridge(self.a, "listen", seconds=0)
        self.assertEqual(turn["context"], self.prompt["context"])
        self.assertNotEqual(turn["request"], ticket)
        with self.assertRaises(ValueError):
            self.bridge(self.a, "listen", seconds=0)
        with self.assertRaises(ValueError):
            self.bridge(self.b, "answer", request=turn["request"], reply="Wrong session")
        self.bridge(self.a, "answer", request=turn["request"], reply="Hello")
        with self.assertRaises(ValueError):
            self.bridge(self.a, "answer", request=turn["request"], reply="Duplicate")
        self.assertEqual(self.q.check(None,ticket)["reply"], "Hello")

    def test_lan_scope(self):
        self.assertEqual(self.q.status("")["clients"], [])
        code = self.bridge(self.a, "pair")["code"]
        token = self.q.pair(code)["token"]
        with self.assertRaises(ValueError):
            self.q.pair(code)
        c, = self.q.status(token)["clients"]
        self.assertEqual(c["id"], self.first)
        self.assertNotIn(self.a, json.dumps(c))
        ticket = self.q.ask(None, self.second, self.prompt)["ticket"]
        for other in (token, "", "bogus"):
            with self.assertRaises(ValueError):
                self.q.ask(other, self.second, self.prompt)
            with self.assertRaises(ValueError):
                self.q.check(other, ticket, True)
        self.assertEqual(self.q.ask(token, self.first, self.prompt)["state"], "waiting")

        self.q.unpair(token)
        self.assertTrue(self.q.status(token)["pairing"])

    def test_cancel_disconnect_expiration(self):
        ticket = self.q.ask(None, self.first, self.prompt)["ticket"]
        request = self.bridge(self.a, "listen", seconds=0)["request"]
        self.assertEqual(self.q.check(None, ticket, True)["state"], "cancelled")
        with self.assertRaises(ValueError):
            self.bridge(self.a, "answer", request=request, reply="late")
        ticket = self.q.ask(None, self.first, self.prompt)["ticket"]
        self.bridge(self.a, "close")
        self.assertIn("disconnected", self.q.check(None,ticket)["reason"])
        self.assertEqual(len(self.q.status(None)["clients"]),1)
        ticket = self.q.ask(None, self.second, self.prompt)["ticket"]
        code = self.bridge(self.b, "pair")["code"]
        import time
        with patch("questions.time.monotonic",return_value=time.monotonic()+3601):
            self.assertEqual(self.q.check(None, ticket)["state"],"failed")
            with self.assertRaises(ValueError):
                self.q.pair(code)

    def test_idle_pair_and_long_answer(self):
        import time
        start = time.monotonic()
        session = self.q.pair(self.bridge(self.a, "pair")["code"], True)
        self.assertFalse(session["remembered"])
        with patch("questions.time.monotonic", return_value=start+601):
            client, = self.q.status(session["token"])["clients"]
            self.assertEqual(client["id"], self.first)
            ticket = self.q.ask(session["token"], self.first, self.prompt)["ticket"]
            turn = self.bridge(self.a, "listen", seconds=0)
        with patch("questions.time.monotonic", return_value=start+1500):
            self.bridge(self.a, "answer", request=turn["request"], reply="Done")
            self.assertEqual(self.q.check(session["token"],ticket)["reply"], "Done")

    def test_remember_reconnect_revoke_and_expiry(self):
        import tempfile
        import time
        scratch = Path(__file__).resolve().parents[1] / ".synagent/scratch/assistant-tests"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as root:
            path = Path(root, "grants.json")
            self.q = Questions(path)
            profile = "f"*64
            code = self.bridge(self.a, "pair", profile=profile)["code"]
            token = self.q.pair(code, True)["token"]
            first = self.q.status(token)["clients"][0]["id"]
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            for secret in (token, self.a, profile, code):
                self.assertNotIn(secret, path.read_text())
            self.q = Questions(path)
            self.assertEqual(self.q.status(token)["offline"]["id"], first)
            ticket = self.q.ask(token, first, self.prompt)["ticket"]
            # Even the public ID and the same name do not prove ownership.
            self.bridge(self.b, "connect", profile=first)
            self.assertFalse(self.q.status(token)["clients"])
            self.assertEqual(self.bridge(self.b, "listen", seconds=0)["state"], "waiting")
            self.bridge(self.a, "connect", profile=profile)
            self.assertTrue(self.q.status(token)["clients"][0]["busy"])
            turn = self.bridge(self.a, "listen", seconds=0)
            self.bridge(self.a, "answer", request=turn["request"], reply="OK")
            self.assertEqual(self.q.check(token,ticket)["reply"], "OK")
            other = self.q.pair(self.bridge(self.a, "pair")["code"], True)["token"]
            with self.assertRaises(ValueError):
                self.q.check(other, ticket)
            self.q.unpair(other)
            self.assertTrue(Questions(path).status(other)["pairing"])
            with patch("questions.time.time", return_value=time.time()+8*86400):
                self.assertTrue(Questions(path).status(token)["pairing"])

    def test_resume_only_undelivered_questions(self):
        profile = "f"*64
        code = self.bridge("c"*32, "pair", profile=profile)["code"]
        token = self.q.pair(code)["token"]
        cid = self.q.status(token)["clients"][0]["id"]
        ticket = self.q.ask(token, cid, self.prompt)["ticket"]
        self.bridge("c"*32, "close")
        self.bridge("d"*32, "connect", profile=profile)
        turn = self.bridge("d"*32, "listen", seconds=0)
        self.bridge("e"*32, "connect", profile=profile)
        self.assertEqual(self.q.check(token,ticket)["state"], "failed")
        self.assertEqual(self.bridge("e"*32, "listen", seconds=0)["state"], "waiting")
        with self.assertRaises(ValueError):
            self.bridge("d"*32, "answer", request=turn["request"], reply="Late", profile=profile)
        ticket = self.q.ask(token, cid, self.prompt)["ticket"]
        self.q.unpair(token)
        self.assertEqual(self.q.check(None,ticket)["state"], "cancelled")

    def test_continuous_sampling(self):
        broker = self.q
        class Bridge:
            def request(self, route, args, post):
                result = broker.bridge(args)
                if args["action"] == "answer":
                    if len(tickets) == 1:
                        tickets.append(broker.ask(None, cid, prompt)["ticket"])
                    else:
                        conn.receive(dict(jsonrpc="2.0", method="notifications/cancelled",
                                          params={"requestId":5}))
                return result
        conn = Connection(Bridge(), {"capabilities":{"sampling":{}}}, "stdio")
        conn.announce()
        cid = self.q.status(None)["clients"][-1]["id"]
        prompt = self.prompt
        tickets = [self.q.ask(None, cid, prompt)["ticket"]]
        def sample(event):
            self.assertTrue(conn.receive(dict(jsonrpc="2.0",id=event["id"],
                result=dict(role="assistant",content={"type":"text","text":str(len(tickets))}))))
        result = conn.tool("assistant_listen", {"continuous":True, "seconds":2}, 5, sample)
        self.assertEqual(result, {"status":"cancelled", "answered":2})
        self.assertEqual([self.q.check(None,t)["reply"] for t in tickets], ["1","2"])
        conn.close()

    def test_sampling_decline_and_wrong_response(self):
        broker = self.q
        class Bridge:
            def request(self, route, args, post):
                return broker.bridge(args)
        conn = Connection(Bridge(), {"capabilities":{"sampling":{}}}, "stdio")
        conn.announce()
        client = self.q.status(None)["clients"][-1]
        ticket = self.q.ask(None, client["id"], self.prompt)["ticket"]
        def decline(event):
            self.assertEqual(event["method"], "sampling/createMessage")
            self.assertFalse(conn.receive(dict(jsonrpc="2.0",id="wrong",result={})))
            self.assertTrue(conn.receive(dict(jsonrpc="2.0",id=event["id"],
                                              error={"code":-1,"message":"Declined"})))
        with self.assertRaisesRegex(ValueError, "Declined"):
            conn.tool("assistant_listen", {}, 5, decline)
        self.assertEqual(self.q.check(None,ticket)["reason"],"Declined")
        conn.close()

    def test_history(self):
        turn = assistant.prompt(dict(message="Ask",history=[dict(role="user",content=str(i))
                               for i in range(10)]), None, None)
        self.assertEqual(len(turn["history"]),8)
        self.assertEqual(turn["question"], "Ask")
        for history in (["bad"],[dict(role="system",content="no")]):
            with self.assertRaises(ValueError):
                assistant.prompt(dict(message="A",history=history), None, None)


if __name__ == "__main__":
    unittest.main()
