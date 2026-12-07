"""HTTP JSON server around one Engine. POST /call {"op": ..., "args": {...}} -> {"ok": true, "result": ...}.
Calls are serialized (one model, one device); the journal records every call. GET /check returns the support-harness
report on the loaded model (`serve --check` runs it at startup; otherwise it runs on the first request while the session
is still fresh; ?mode=full, ?head_math=probe).

Security model (read before exposing the port):
- Every request must carry the shared token in the X-Lab-Token header. The token comes from $INTERPCTL_TOKEN (or the
  legacy $LAB_TOKEN); if neither is set, `serve` reuses or creates a random token in the token file
  ($INTERPCTL_TOKEN_FILE, default ~/.config/interpctl/token, mode 600) and the CLI reads it from there. `--no-token`
  turns authentication off and is refused unless the server binds a loopback address.
- The default bind address is 127.0.0.1. Binding anything else (e.g. 0.0.0.0 or a node address) requires a token.
- POST bodies must be `Content-Type: application/json` and requests carrying a browser `Origin` header are rejected, so a
  web page cannot drive the server (no simple cross-site POST, no DNS-rebinding call from a browser).
- Op `trace` executes arbitrary Python in the server process; it is off unless `serve --allow-trace`.
- An authenticated client can make the server read and write files under paths it names (edit_export / edit_import /
  edit_export_lora / saved arrays, kernel iv values from .npy) with the server user's permissions. Treat the token as
  equivalent to a shell account of the user running the server.

Optional role tokens ($LAB_ROLES_FILE, JSON {role: token}, or `roles=`): a request carrying a role's token runs with
`eng.role` set to that role (the main token holder is "admin"), so an Engine subclass can restrict what each role may do."""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import secrets
import socket
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

from .engine import Engine, LabError

MAX_BODY = 64 * 2**20  # bytes; a request larger than this is refused before it is read


def token_file() -> Path:
    if os.environ.get("INTERPCTL_TOKEN_FILE"):
        return Path(os.environ["INTERPCTL_TOKEN_FILE"]).expanduser()
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "interpctl" / "token"


def env_token() -> str:
    return os.environ.get("INTERPCTL_TOKEN") or os.environ.get("LAB_TOKEN") or ""


def client_token() -> str:
    """The token the CLI sends: $INTERPCTL_TOKEN / $LAB_TOKEN, else the token file if it exists, else ''."""
    t = env_token()
    if t:
        return t
    try:
        return token_file().read_text().strip()
    except OSError:
        return ""


def _server_token() -> tuple[str, str]:
    """(token, where it came from) for `serve`: the environment, else the token file (created mode 600 if missing)."""
    t = env_token()
    if t:
        return t, "environment"
    f = token_file()
    if f.exists():
        t = f.read_text().strip()
        if t:
            return t, str(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(f.parent, 0o700)
    except OSError:
        pass
    t = secrets.token_urlsafe(32)
    fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(t + "\n")
    return t, f"{f} (new)"


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    if not host:  # "" binds every interface
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        try:
            return all(ipaddress.ip_address(a[4][0]).is_loopback for a in socket.getaddrinfo(host, None))
        except OSError:
            return False


def serve(model: str, host: str = "127.0.0.1", port: int = 8765, device: str | None = None, dtype: str | None = None,
          workdir: str = "interpctl_runs", allow_trace: bool = False, tf32: bool = False, roles: dict | None = None,
          no_token: bool = False, check: str | None = None):
    holder = {}
    lock = threading.Lock()
    if no_token:
        if not is_loopback(host):
            raise SystemExit(f"refusing --no-token on non-loopback address {host!r}: anyone who can reach the port could "
                             "drive the server (and read / write files as this user)")
        if allow_trace:
            raise SystemExit("refusing --allow-trace together with --no-token (trace runs arbitrary code)")
        token, where = "", "disabled"
    else:
        token, where = _server_token()
    if roles is None and os.environ.get("LAB_ROLES_FILE"):
        with open(os.environ["LAB_ROLES_FILE"]) as fh:
            roles = json.load(fh)
    by_token = {v: k for k, v in (roles or {}).items()}

    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _role(self):
            """'admin' for the main token (or when authentication is off), the role whose token was sent, else None."""
            got = self.headers.get("X-Lab-Token", "").encode()
            if not token and not by_token:
                return "admin"
            if token and hmac.compare_digest(got, token.encode()):
                return "admin"
            return next((r for t, r in by_token.items() if hmac.compare_digest(got, t.encode())), None)

        def _authorized(self):
            if self.headers.get("Origin"):
                self._send(403, {"ok": False, "error": "browser requests (Origin header) are not accepted"})
                return False
            if self._role() is None:
                self._send(401, {"ok": False, "error": "missing or wrong X-Lab-Token (set INTERPCTL_TOKEN or use the token file)"})
                return False
            return True

        def do_GET(self):
            if not self._authorized():
                return
            path, _, query = self.path.partition("?")
            if path == "/help":
                self._send(200, {"ok": True, "result": holder['eng'].ops_help()})
            elif path == "/check":
                self._check({k: v[-1] for k, v in parse_qs(query).items()})
            else:
                self._send(404, {"ok": False, "error": "GET /help, GET /check or POST /call"})

        def _check(self, q):
            """The support harness on this model: the report `serve --check` cached, else a run now if the session is fresh.
            A cached full report also answers a quick request."""
            from . import support  # here, not at import: the server starts even if the harness module cannot load

            mode, probe = q.get("mode"), q.get("head_math")
            if q.get("full", "").lower() in ("1", "true", "yes"):
                mode = "full"

            def cached():
                got = holder.get("check")
                return got if probe is None and got is not None and (mode or "quick") in ("quick", got["mode"]) else None

            if (got := cached()) is not None:
                self._send(200, {"ok": True, "result": got})
                return
            if self._role() != "admin":
                self._send(403, {"ok": False, "error": "running the check needs the main token (role admin)"})
                return
            try:
                with lock:
                    res = cached()  # another request may have run it while this one waited for the lock
                    if res is None:
                        holder["eng"].role = self._role()
                        res = support.check(holder["eng"], mode=mode or "quick", head_math=probe)
                        if probe is None and not (res["mode"] != "full" and (holder.get("check") or {}).get("mode") == "full"):
                            holder["check"] = res  # a quick run never replaces a cached full report
                self._send(200, {"ok": True, "result": res})
            except LabError as e:
                self._send(409, {"ok": False, "error": f"LabError: {e}"})
            except Exception as e:  # noqa: BLE001
                self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})

        def do_POST(self):
            if not self._authorized():
                return
            if self.path != "/call":
                self._send(404, {"ok": False, "error": "GET /help, GET /check or POST /call"})
                return
            if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                self._send(415, {"ok": False, "error": "Content-Type must be application/json"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                n = -1
            if n < 0 or n > MAX_BODY:
                self._send(413, {"ok": False, "error": f"Content-Length must be between 0 and {MAX_BODY}"})
                return
            try:
                req = json.loads(self.rfile.read(n))
                with lock:
                    holder['eng'].role = self._role()
                    res = holder['eng'].call(req["op"], req.get("args") or {})
                self._send(200, {"ok": True, "result": res})
            except (LabError, TypeError, KeyError, ValueError) as e:
                self._send(400, {"ok": False, "error": f"{type(e).__name__}: {e}"})
            except Exception as e:  # keep the server alive; report the trace to the (authenticated) caller
                self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})

        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer((host, port), H)  # bind first: a busy port fails before the model loads
    eng = holder["eng"] = Engine(model, device=device, dtype=dtype, workdir=workdir, tf32=tf32)
    eng.allow_trace = allow_trace  # op `trace` runs arbitrary code in this process: off unless asked for
    if check:  # the harness needs a fresh session: run it before the port serves anything, cache the report for GET /check
        from . import support

        print(f"interpctl server: checking {model} ({check} mode) ...", flush=True)
        rep = holder["check"] = support.check(eng, mode=check)
        print(f"interpctl server: check done in {rep['secs']} s: " + ", ".join(f"{len(rep[k])} {k}" for k in
              ("trusted", "unverified", "refused", "failed", "not_checked")) + " (`interpctl check` prints the report)", flush=True)
    print(f"interpctl server: {model} on {eng.device}, http://{host}:{port}" + (" (trace ENABLED)" if allow_trace else "")
          + (f" (token: {where})" if token else " (NO TOKEN: loopback only)")
          + (f" (roles: {sorted(by_token.values())})" if by_token else "") + (" (tf32)" if eng.tf32 else ""), flush=True)
    httpd.serve_forever()
