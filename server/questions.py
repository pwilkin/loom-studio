"""In-memory questions and scoped browser pairings shared by both MCP transports."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import threading
import time


HTTP_IDLE = 300
ASSISTANT_IDLE = 8 * 3600
TURN_TIMEOUT = 3600
REMEMBER_FOR = 7 * 86400


def _digest(secret):
    return hashlib.sha256(secret.encode()).hexdigest()


class Questions:
    def __init__(self, path=None):
        self.changed = threading.Condition()
        self.clients = {}
        self.turns = {}
        self.pairs = {}
        # Browser tokens never reach disk. Only explicitly remembered grants survive restart.
        self.path = Path(path) if path else None
        self.tabs = {}
        if self.path and self.path.exists():
            self.tabs = json.loads(self.path.read_text())
            self._expire()

    def _save(self):
        if self.path:
            records = {k: v for k, v in self.tabs.items() if v["remember"]}
            pending = self.path.with_suffix("." + secrets.token_hex(8) + ".pending")
            with os.fdopen(os.open(pending, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
                json.dump(records, out)
            os.replace(pending, self.path)

    def _finish(self, turn, state, **result):
        turn.update(state=state, expires=time.monotonic() + 900, **result)
        turn.pop("prompt", None)
        self.changed.notify_all()

    def _drop(self, key):
        client = self.clients.pop(key, None)
        if client:
            self.pairs = {k: v for k, v in self.pairs.items() if v[0] != client["id"]}
            self.changed.notify_all()
            for turn in self.turns.values():
                if turn["client"] == client["id"] and "prompt" in turn:
                    if client["resumable"] and turn["state"] == "waiting":
                        continue  # Still undelivered. Never replay a question already taken.
                    self._finish(turn, "failed", reason="The MCP client disconnected.")

    def _expire(self):
        now = time.monotonic()
        for key, client in list(self.clients.items()):
            if client["expires"] <= now:
                self._drop(key)
        for key, turn in list(self.turns.items()):
            if turn["expires"] <= now:
                if "prompt" in turn:
                    self._finish(turn, "failed", reason="The client did not answer in time.")
                else:
                    del self.turns[key]
        for key, (_, deadline) in list(self.pairs.items()):
            if deadline <= now:
                del self.pairs[key]
        expired = [key for key, tab in self.tabs.items() if tab["until"] <= time.time()]
        for key in expired:
            self._revoke(key)
        if expired:
            self._save()

    def _active(self, client):
        return next((t for t in self.turns.values()
                     if t["client"] == client and "prompt" in t), None)

    def pair(self, code, remember=False):
        with self.changed:
            self._expire()
            entry = self.pairs.pop(code.strip(), None) if isinstance(code, str) else None
            if not entry:
                raise ValueError("Invalid or expired pairing code.")
            client = next(c for c in self.clients.values() if c["id"] == entry[0])
            token = secrets.token_urlsafe(32)
            remember = bool(remember and client["resumable"] and self.path)
            self.tabs[_digest(token)] = dict(client=entry[0], resumable=client["resumable"],
                                             remember=remember, name=client["name"],
                                             until=time.time() + (REMEMBER_FOR if remember else ASSISTANT_IDLE))
            if remember:
                self._save()
            return {"token": token, "remembered": remember}

    def _revoke(self, key):
        tab = self.tabs.pop(key, None)
        if tab:
            for turn in self.turns.values():
                if turn["owner"] == key and "prompt" in turn:
                    self._finish(turn, "cancelled")
        return tab

    def unpair(self, token):
        with self.changed:
            tab = self._revoke(_digest(token or ""))
            if tab and tab["remember"]:
                self._save()
            return {"unpaired": True}

    def _scope(self, token):
        if token is None:  # loopback browser
            return None
        tab = self.tabs.get(_digest(token))
        if not tab:
            raise ValueError("Pair this tab with your MCP client.")
        return tab["client"]

    def status(self, token):
        with self.changed:
            self._expire()
            if token is not None and _digest(token) not in self.tabs:
                return {"pairing": True, "clients": []}
            scope = self._scope(token)
            now = time.monotonic()
            rows = []
            for client in self.clients.values():
                if scope and scope != client["id"]:
                    continue
                rows.append({**{k: client[k] for k in ("id", "name", "transport", "sampling", "resumable")},
                             "listening": client["listening"] > now,
                             "busy": bool(self._active(client["id"])),
                             "age": int(now - client["seen"])})
            result = {"clients": rows, "paired": bool(scope)}
            if scope:
                tab = self.tabs[_digest(token)]
                result.update(remembered=tab["remember"], until=tab["until"])
                if not rows and tab["resumable"]:
                    result["offline"] = dict(id=scope, name=tab["name"], busy=bool(self._active(scope)))
            return result

    def ask(self, token, client_id, prompt):
        with self.changed:
            self._expire()
            scope = self._scope(token)
            owner = _digest(token) if token is not None else None
            offline_ok = scope and self.tabs[owner]["resumable"]
            connected = any(c["id"] == client_id for c in self.clients.values())
            if (scope and client_id != scope) or not (connected or offline_ok):
                raise ValueError("Select a connected MCP client.")
            if self._active(client_id):
                raise ValueError("This client already has a question.")
            if len(self.turns) >= 256:
                raise ValueError("Too many questions. Try again shortly.")
            ticket = secrets.token_urlsafe(24)
            self.turns[ticket] = dict(client=client_id, owner=owner, prompt=prompt, state="waiting",
                                      request=secrets.token_urlsafe(18), expires=time.monotonic()+TURN_TIMEOUT)
            self.changed.notify_all()
            return {"ticket": ticket, "state": "waiting"}

    def check(self, token, ticket, cancel=False):
        with self.changed:
            self._expire()
            scope = self._scope(token)
            turn = self.turns.get(ticket)
            if not turn or (scope and turn["owner"] != _digest(token)):
                raise ValueError("Question expired or unavailable.")
            if cancel and "prompt" in turn:
                self._finish(turn, "cancelled")
            return {k: turn[k] for k in ("state", "reply", "reason", "model") if k in turn}

    def bridge(self, data):
        """Only the local MCP bridge knows the private key for each connection."""
        key, action = data["key"], data["action"]
        if not isinstance(key, str) or len(key) < 32:
            raise ValueError("Invalid connection key")
        with self.changed:
            self._expire()
            if action == "close":
                self._drop(key)
                return {"closed": True}
            now = time.monotonic()
            if key not in self.clients:
                profile = data.get("profile")
                cid = _digest(profile) if profile else secrets.token_hex(10)
                prior = next((k for k, c in self.clients.items() if c["id"] == cid), None)
                if prior:
                    if action != "connect":
                        raise ValueError("This assistant moved to another connection.")
                    self._drop(prior)
                if action not in ("connect", "touch", "pair", "listen"):
                    raise ValueError("This MCP session has expired.")
                if len(self.clients) >= 64:
                    raise ValueError("Too many MCP connections")
                self.clients[key] = dict(id=cid, resumable=bool(profile), name=str(data["name"])[:80],
                                         transport=data["transport"], sampling=bool(data["sampling"]),
                                         listening=0, idle=HTTP_IDLE)
            client = self.clients[key]
            cid = client["id"]
            if action in ("pair", "listen") or client["resumable"]:
                client["idle"] = ASSISTANT_IDLE
            client.update(seen=now, expires=now+(65 if client["transport"] == "stdio" else client["idle"]))
            if action in ("touch", "connect"):
                return {"connected": True}
            if action == "pair":
                code = secrets.token_hex(8)
                self.pairs = {k: v for k, v in self.pairs.items() if v[0] != cid}
                self.pairs[code] = (cid, now+120)
                return {"code": code, "expiresInSeconds": 120, "resumable": client["resumable"],
                        "paired": any(t["client"] == cid for t in self.tabs.values())}
            turn = self._active(cid)
            if action == "listen":
                if not turn:
                    client["listening"] = now+4
                    self.changed.wait_for(lambda: self._active(cid) or key not in self.clients,
                                          timeout=min(2, max(0, data["seconds"])))
                    self._expire()
                    if self.clients.get(key) is not client:
                        raise ValueError("The MCP client disconnected.")
                    turn = self._active(cid)
                if not turn:
                    return {"state": "waiting"}
                if turn["state"] != "waiting":
                    raise ValueError("Answer the current question before listening again.")
                client["listening"] = 0
                turn.update(state="answering", expires=time.monotonic()+TURN_TIMEOUT)
                return {"state": "answering", "request": turn["request"], **turn["prompt"]}
            if action == "idle":
                client["listening"] = 0
                return {"idle": True}
            active = turn and turn["state"] == "answering" and turn["request"] == data["request"]
            if action == "pending":
                return {"pending": bool(active)}
            if not active:
                raise ValueError("This question is no longer pending for this client.")
            if action == "fail":
                self._finish(turn, "failed", reason=str(data["reason"])[:400])
            elif action == "answer":
                reply = data["reply"]
                if not isinstance(reply, str) or not reply.strip() or len(reply) > 65536:
                    raise ValueError("Expected a text answer of up to 65536 characters")
                self._finish(turn, "answered", reply=reply, model=str(data.get("model", ""))[:100])
            else:
                raise ValueError("Unknown assistant action")
            return {"delivered": True}
