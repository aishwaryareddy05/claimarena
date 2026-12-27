"""The live screen. Double-click start.bat, or run:  python live_app.py

On a server, set CLAIMARENA_PUBLIC=1. Visitors then share daily limits, lessons are off, and errors stay private.
"""
import json
import os
import queue
import random
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from build_demo import page, training
from claimarena.live import EDITABLE, Arena, Edit, apply_edits, what_changed
from claimarena.llm import AIClient, AIUnavailable
from claimarena.models import Claim

PUBLIC = os.getenv("CLAIMARENA_PUBLIC") == "1"
PORT = int(os.getenv("PORT", "10000") if PUBLIC else os.getenv("CLAIMARENA_PORT", "8420"))
ORIGIN = os.getenv("CLAIMARENA_ORIGIN", "")          # the one website that may use a public server
CLAIMS_A_DAY = int(os.getenv("CLAIMARENA_CLAIMS_A_DAY", "120"))
AI_CALLS_A_DAY = int(os.getenv("CLAIMARENA_AI_CALLS_A_DAY", "1800"))
CLAIMS_AN_HOUR_EACH, AT_ONCE = 12, 3
os.chdir(Path(__file__).resolve().parent)
PAGE = page(dict(training=training())).encode()
TRICKS = dict(short_records="a longer stay than real, with records for only some days", reused_bill="a bill number that was already used", ghost_group="three claims paid to one bank account",
              same_bill_new_number="an earlier bill copied under a new number", extra_medicines="extra medicines added to the bill",
              copied_care_record="a nursing chart copied from day to day")
SHOWN = ("patient", "hospital", "admission_form", "discharge_summary", "bill", "medicine_record", "nursing_chart", "lab_reports",
         "hospital_ledger_copy", "claim_id")

arena = Arena(AIClient.from_env())


class Limits:
    """Keeps a public server from spending too much. Counts start again if the server restarts."""

    def __init__(self, now=time.time):
        self.now, self.lock, self.day, self.claims, self.calls_before = now, threading.Lock(), 0, 0, 0
        self.visits: dict[str, list[float]] = {}
        self.seats = threading.BoundedSemaphore(AT_ONCE)

    def refuse(self, visitor: str, calls: int) -> str:
        """Counts one new claim, or says why it is not possible now."""
        with self.lock:
            now = self.now()
            if int(now // 86400) != self.day:
                self.day, self.claims, self.calls_before, self.visits = int(now // 86400), 0, calls, {}
            recent = [t for t in self.visits.get(visitor, []) if now - t < 3600]
            if self.claims >= CLAIMS_A_DAY or calls - self.calls_before >= AI_CALLS_A_DAY:
                return "Today's limit for live claims is used up. Please replay a saved discussion, or come back tomorrow."
            if len(recent) >= CLAIMS_AN_HOUR_EACH:
                return "You have run many claims this hour. Please replay a saved discussion, or try again later."
            self.claims += 1
            self.visits[visitor] = recent + [now]
            return ""


limits = Limits()
waiting: dict[str, dict] = {}   # claims created but not yet discussed. The answer stays here until the verdict.


def view(raw: dict) -> dict:
    return {k: raw[k] for k in SHOWN}


def new_claim(kind: str) -> dict:
    if kind == "surprise":
        kind = random.choice(["fake", "fake", "honest"])
    if kind == "fake" and random.random() < 0.5:  # one of the six tricks the pattern model was trained on
        raw, trick = arena.linked_fake()
        item = dict(kind="fake", raw=raw, plan=None, before=None, trick=TRICKS[trick])
    elif kind == "fake":
        before, raw, plan = arena.invent_fake()
        item = dict(kind="fake", raw=raw, plan=plan, before=before)
    else:
        item = dict(kind=kind, raw=arena.for_visitor() if kind == "own" else arena.honest(), plan=None, before=None)
    key = uuid.uuid4().hex
    waiting[key] = item
    while len(waiting) > 50:
        waiting.pop(next(iter(waiting)))
    return dict(key=key, claim=view(item["raw"]), editable=list(EDITABLE) if kind == "own" else [])


def run(key: str, edits: list[dict], send) -> None:
    item = waiting.pop(key, None)
    if not item:
        return send("problem", dict(text="That claim has already been discussed. Please start a new one."))
    raw = item["raw"]
    if item["kind"] == "own" and edits:
        try:
            changes = [Edit(**e) for e in edits]
            if PUBLIC and any(len(str(e.value)) > 60 for e in changes):
                raise ValueError("please use shorter words")
            raw = apply_edits(raw, changes, keep_ledger=True)
        except (ValueError, KeyError, TypeError) as error:
            waiting[key] = item
            return send("problem", dict(text=f"Please check your changes: {error}"))
        send("claim", view(raw))
    c = Claim.model_validate(raw)
    case = arena.discuss(c, tell=send)
    if case.problem:  # an unfinished discussion says nothing about the team's skill
        return send("problem", dict(text=private(AIUnavailable(f"{case.problem} Code: {arena.ai.last_problem or 'none'}"))))
    plan, stopped = item["plan"], case.verdict.action != "looks_fine"
    trick = plan.trick if plan else item.get("trick", "")
    if not (PUBLIC and item["kind"] == "own"):
        arena.record(c, item["kind"], trick, case)
    if item["kind"] == "fake":
        send("reveal", dict(kind="fake", trick=trick, stopped=stopped, changes=what_changed(item["before"], plan.edits) if plan else []))
        if plan and not stopped and not PUBLIC:  # learning takes many AI calls
            arena.learn(c, plan, tell=lambda text: send("learning", dict(text=text)))
    elif item["kind"] == "own" and edits:
        send("reveal", dict(kind="own", trick="", stopped=stopped, changes=what_changed(item["raw"], changes)))
    elif item["kind"] == "honest":
        send("reveal", dict(kind="honest", trick="", stopped=case.verdict.action != "looks_fine", changes=[]))
    send("score", arena.score())


def private(error: Exception) -> str:
    """Visitors never see the details of an error. They go to the server's own log."""
    if PUBLIC:
        print(f"{type(error).__name__}: {str(error)[:200]}", flush=True)
        return "The live team is busy or did not answer. Please try again in a minute, or replay a saved discussion."
    return f"The AI model did not answer: {error}" if isinstance(error, AIUnavailable) else f"Something went wrong: {type(error).__name__}: {error}"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60

    def log_message(self, *_):
        pass

    def allowed(self) -> bool:
        """Only this computer's own page may use the app."""
        if PUBLIC:  # a browser always names the website that sends a POST
            return self.headers.get("Origin") == ORIGIN or self.command == "GET"
        home = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in home and (not origin or origin.removeprefix("http://") in home)

    def reply(self, code: int, body: bytes, kind: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.cross_site()
        self.end_headers()
        self.wfile.write(body)

    def cross_site(self) -> None:
        if PUBLIC and ORIGIN:
            self.send_header("Access-Control-Allow-Origin", ORIGIN)
            self.send_header("Vary", "Origin")

    def visitor(self) -> str:
        return (self.headers.get("CF-Connecting-IP") or self.headers.get("X-Forwarded-For", "").split(",")[0]).strip() or self.client_address[0]

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.send_header("Access-Control-Allow-Methods", "GET, POST")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "3600")
        self.cross_site()
        self.end_headers()

    def json(self, data, code: int = 200) -> None:
        self.reply(code, json.dumps(data, ensure_ascii=False).encode())

    def do_GET(self):
        if PUBLIC and self.path == "/health":
            return self.json(dict(ok=True))
        if PUBLIC and self.path == "/" and ORIGIN:  # people should see the main page, which uses this server
            self.send_response(302)
            self.send_header("Location", os.getenv("CLAIMARENA_HOME", ORIGIN))
            self.send_header("Content-Length", "0")
            return self.end_headers()
        if not self.allowed():
            return self.json(dict(error="Not allowed"), 403)
        if self.path == "/":
            return self.reply(200, PAGE, "text/html")
        if self.path == "/api/state":
            problem = arena.ai.last_problem if arena.ai else "no key"
            usable = arena.ai and not (PUBLIC and problem in ("401", "402", "403", "404", "412"))  # a new key restarts the server
            return self.json(dict(ai=arena.ai.model.split("/")[-1] if usable else "", problem=problem, score=arena.score()))
        self.json(dict(error="Not found"), 404)

    def do_POST(self):
        if not self.allowed():
            self.close_connection = True  # the body was not read
            return self.json(dict(error="Not allowed"), 403)
        size = int(self.headers.get("Content-Length") or 0)
        if size > 20_000:
            self.close_connection = True
            return self.json(dict(error="Too large"), 413)
        try:
            body = json.loads(self.rfile.read(size) or b"{}")
        except ValueError:
            return self.json(dict(error="Not valid"), 400)
        if self.path == "/api/new":
            if body.get("kind") not in ("surprise", "fake", "honest", "own"):
                return self.json(dict(error="Unknown kind of claim"), 400)
            if PUBLIC and (why := limits.refuse(self.visitor(), arena.ai.calls if arena.ai else 0)):
                return self.json(dict(error=why), 429)
            try:
                return self.json(new_claim(body["kind"]))
            except AIUnavailable as error:
                return self.json(dict(error=private(error)), 503)
        if self.path == "/api/discuss":
            if not isinstance(body.get("edits") or [], list) or len(body.get("edits") or []) > 20:
                return self.json(dict(error="Not valid"), 400)
            return self.stream(lambda send: run(str(body.get("key")), body.get("edits") or [], send))
        self.json(dict(error="Not found"), 404)

    def stream(self, work) -> None:
        """Sends each message as one line of JSON, the moment it happens."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.cross_site()
        self.end_headers()
        self.close_connection = True
        lines: queue.Queue = queue.Queue()

        def job():
            seat = not PUBLIC or limits.seats.acquire(timeout=40)
            try:
                if not seat:
                    raise AIUnavailable("busy")
                work(lambda event, data: lines.put(dict(event=event, data=data)))
            except AIUnavailable as error:
                lines.put(dict(event="problem", data=dict(text=private(error))))
            except Exception as error:  # show it on the screen instead of hanging
                lines.put(dict(event="problem", data=dict(text=private(error))))
            finally:
                if PUBLIC and seat:
                    limits.seats.release()
            lines.put(None)
        threading.Thread(target=job, daemon=True).start()
        try:
            while (line := lines.get()) is not None:
                self.wfile.write((json.dumps(line, ensure_ascii=False) + "\n").encode())
                self.wfile.flush()
        except OSError:
            pass  # the page was closed


class OneServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"  # Windows would let an old copy and a new copy share the address


if __name__ == "__main__":
    try:
        server = OneServer(("0.0.0.0" if PUBLIC else "127.0.0.1", PORT), Handler)
    except OSError:
        raise SystemExit("ClaimArena is already open in another window. Close that black window first, then double-click start.bat again.")
    print(f"\nClaimArena is running at http://localhost:{PORT}")
    print(f"AI model: {arena.ai.model if arena.ai else 'none yet. Close this window, run connect_ai.py, then start again.'}")
    print("Keep this window open while you use it. Press Ctrl+C or close it to stop.\n")
    if not PUBLIC and not os.getenv("CLAIMARENA_NO_BROWSER"):
        threading.Timer(0.8, lambda: webbrowser.open(f"http://localhost:{PORT}")).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
