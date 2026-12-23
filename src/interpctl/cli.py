"""interpctl serve --model M [--check[=quick|full]]   |   interpctl <op> ['<json args>' | key=value ...]   |   interpctl help [op]
interpctl check [full=true] [head_math=probe] [save=PATH [force=true]] [--text]

`check` reports which ops to trust on the served model: the support harness runs every op with an identity check where one
exists (`serve --check` runs it at startup and caches it; otherwise it runs on the first `check` of a fresh session). JSON by
default; --text prints a table. Groups: trusted (identity held), unverified (ran; nothing checked the numbers), refused (with
the alternative the refusal names), failed, not_checked. save=PATH also writes the report as a real_<model>.json for the
support matrix (PATH ending in .json: that file; else a directory, created if missing, that gets real_<model>.json). It
refuses to replace a full float32 run's file with a quick-mode or non-float32 report unless force=true. head_math=probe tests the head-internal ops on a softmax model whose type they
do not list, without enabling them.

key=value values are parsed as JSON when possible (numbers, lists, objects), else kept as strings.
Files of a remote server: paths in args are resolved ON THE SERVER. For `edit_export` the client-side key save_to=<local dir>
writes the exported files there (it sets inline=true); for `edit_import` load_from=<local dir> uploads a local export.
Server address: $INTERPCTL_URL (or $LAB_URL; default http://127.0.0.1:8765). The token sent as X-Lab-Token is
$INTERPCTL_TOKEN (or $LAB_TOKEN), else the token file `serve` wrote ($INTERPCTL_TOKEN_FILE, default
~/.config/interpctl/token)."""

from __future__ import annotations

import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


def _parse(argv):
    if len(argv) == 1 and argv[0].lstrip().startswith("{"):
        return json.loads(argv[0])
    out = {}
    for a in argv:
        k, _, v = a.partition("=")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


EXPORT_FILES = ("manifest.json", "diffs.safetensors")  # = ops_edit.EXPORT_FILES (not imported: no torch on every CLI call)


def _local_files(op: str, args: dict):
    """Client-side keys of the edit file ops, turned into op arguments; returns the save_to dir of edit_export (or None);
    load_from=<dir> of edit_import becomes files_b64."""
    save_to = None
    if op == "edit_export" and "save_to" in args:
        save_to = os.path.expanduser(str(args.pop("save_to")))
        args.setdefault("inline", True)
    if op == "edit_import" and "load_from" in args:
        d = os.path.expanduser(str(args.pop("load_from")))
        try:
            args["files_b64"] = {f: base64.b64encode(Path(d, f).read_bytes()).decode() for f in EXPORT_FILES}
        except OSError as e:
            raise SystemExit(f"load_from={d}: {e}") from None
    return save_to


def _save_files(res: dict, save_to: str):
    """Write the inline files of an edit_export result to save_to and replace them by `saved_to` in the printed result."""
    os.makedirs(save_to, exist_ok=True)
    for f, b in res.pop("files_b64").items():
        with open(os.path.join(save_to, f), "wb") as fh:
            fh.write(base64.b64decode(b))
    res["saved_to"] = os.path.abspath(save_to)


def _client_token() -> str:
    # same lookup as server.client_token, without importing the server (and torch) on every CLI call
    t = os.environ.get("INTERPCTL_TOKEN") or os.environ.get("LAB_TOKEN")
    if t:
        return t
    if os.environ.get("INTERPCTL_TOKEN_FILE"):
        f = os.path.expanduser(os.environ["INTERPCTL_TOKEN_FILE"])
    else:
        f = os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config"), "interpctl", "token")
    try:
        with open(f) as fh:
            return fh.read().strip()
    except OSError:
        return ""


CHECK_HELP = ("args: [full=true] [head_math=probe] [save=PATH [force=true]] [--text]  (a CLI command, GET /check; not an op)\n"
              "Which ops to trust on the served model: the support harness on it, grouped as trusted (identity held), unverified "
              "(ran; nothing checked the numbers), refused (with the named alternative), failed and not_checked. Needs a fresh "
              "session, or `serve --check` (cached at startup). save=PATH writes a real_<model>.json for the support matrix (PATH "
              "ending in .json: that file, else a directory); it does not replace a full float32 run's file with a quick or "
              "non-float32 report unless force=true; "
              "head_math=probe tests the head-internal ops on this model without enabling them.")


def _save_target(save) -> tuple[str, bool]:
    """(path, is_dir) for check save=PATH, validated and with its directories created before the check runs: PATH ending in
    .json is the file to write, anything else a directory for real_<model>.json. Raises OSError / ValueError if unusable."""
    path = os.path.expanduser(str(save))
    is_dir = not path.lower().endswith(".json")
    d = path if is_dir else (os.path.dirname(path) or ".")
    os.makedirs(d, exist_ok=True)  # raises if a path component is a file
    if not is_dir and os.path.isdir(path):
        raise ValueError(f"{path} is a directory; give a .json file or a directory without the suffix")
    if not os.access(d, os.W_OK):
        raise ValueError(f"{d} is not writable")
    return path, is_dir


def _check(url: str, hdr: dict, argv: list) -> int:
    """`interpctl check`: GET /check, print the report (JSON, or a table with --text), optionally save it as real_<model>.json."""
    import urllib.parse

    text = "--text" in argv
    args = _parse([a for a in argv if a != "--text"])
    save = args.pop("save", None)
    force = args.pop("force", False) in (True, "true", 1)
    q = {}
    if args.pop("full", False) in (True, "true", 1):
        q["mode"] = "full"
    if "mode" in args:
        q["mode"] = str(args.pop("mode"))
    if "head_math" in args:
        q["head_math"] = str(args.pop("head_math"))
    if args:
        print(f"check: unknown arguments {sorted(args)}; see `interpctl help check`", file=sys.stderr)
        return 2
    if save:
        if q.get("head_math"):
            print("check: save= takes a harness report, not a head_math probe", file=sys.stderr)
            return 2
        try:  # before the (long) check: a bad destination fails now, not after it
            path, is_dir = _save_target(save)
        except (OSError, ValueError) as e:
            print(f"check: save={save}: {e}", file=sys.stderr)
            return 2
    req = urllib.request.Request(url + "/check" + ("?" + urllib.parse.urlencode(q) if q else ""), headers=hdr)
    try:
        resp = json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        try:
            resp = json.load(e)
        except json.JSONDecodeError:
            print(f"server returned {e.code}", file=sys.stderr)
            return 1
    if not resp.get("ok"):
        print(json.dumps(resp, indent=1), file=sys.stderr)
        return 1
    rep = resp["result"]
    code = 0
    if save:
        from .support import real_tag, save_real  # torch is imported only here

        if is_dir:
            path = os.path.join(path, f"real_{real_tag(rep['model'])}.json")
        try:
            print(f"saved {os.path.abspath(save_real(rep, path, force=force))}", file=sys.stderr)
        except (OSError, ValueError) as e:  # the report is still printed below: the check is not lost
            print(f"check: not saved: {e}", file=sys.stderr)
            code = 1
    if text:
        from .support import summarize

        print(summarize(rep))
    else:
        print(json.dumps(rep, separators=(",", ":")))
    return code


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "serve":
        import argparse

        from .server import serve
        p = argparse.ArgumentParser("interpctl serve")
        p.add_argument("--model", required=True, help="Hub id or local path, or a tiny random test model "
                       "(mock-tiny-qwen3, mock-tiny-gemma2, mock-linear, mock-mamba2, mock-hybrid, ...)")
        p.add_argument("--port", type=int, default=8765)
        p.add_argument("--host", default="127.0.0.1", help="bind address (default loopback; any other address requires a token)")
        p.add_argument("--device", default=None)
        p.add_argument("--dtype", default=None, help="default: float32 on cpu; on cuda/mps float32 if the model fits in memory in fp32 (1.2 x 4 bytes x parameters + 2 GiB "
                       "<= free memory), else bfloat16 with a warning (bf16 breaks exact identities and adds ~0.1-0.5 logit of noise). "
                       "An explicit value always wins; `info` / `precision` report the choice")
        p.add_argument("--workdir", default="interpctl_runs", help="journal, arrays and exports go here")
        p.add_argument("--allow-trace", action="store_true", help="enable op `trace` (arbitrary code in the server process; trusted agents only)")
        p.add_argument("--no-token", action="store_true", help="disable the request token (loopback only; single-user machines)")
        p.add_argument("--tf32", action="store_true", help="TF32 matmuls on CUDA (fp32 model ~3-8x faster; check `controls`)")
        p.add_argument("--check", nargs="?", const="quick", choices=("quick", "full"), default=None,
                       help="run the support harness on the model before serving and cache the report (`interpctl check`); "
                            "quick (default) skips composition, edit_from_model, diff_run, edit_export_lora, mlp_cov and null_test")
        a = p.parse_args(argv[1:])
        serve(a.model, a.host, a.port, a.device, a.dtype, a.workdir, a.allow_trace, a.tf32, no_token=a.no_token, check=a.check)
        return 0
    url = os.environ.get("INTERPCTL_URL") or os.environ.get("LAB_URL") or "http://127.0.0.1:8765"
    if argv[0].lstrip().startswith("{"):
        print("usage: interpctl <op> '<json args>'  (the op name comes first; see `interpctl help`)", file=sys.stderr)
        return 2
    tok = _client_token()
    hdr = {"X-Lab-Token": tok} if tok else {}
    try:
        if argv[0] == "check":
            return _check(url, hdr, argv[1:])
        if argv[0] == "help":
            res = json.load(urllib.request.urlopen(urllib.request.Request(url + "/help", headers=hdr)))["result"]
            res["check"] = CHECK_HELP
            if len(argv) > 1:
                print(f"{argv[1]}: {res.get(argv[1], 'unknown op')}")
            else:
                for k, v in res.items():
                    lines = v.splitlines()
                    print(f"- {k}: {lines[1] if len(lines) > 1 else ''}\n    {lines[0]}")
            return 0
        args = _parse(argv[1:])
        save_to = _local_files(argv[0], args)
        body = json.dumps({"op": argv[0], "args": args}).encode()
        req = urllib.request.Request(url + "/call", body, {"Content-Type": "application/json", **hdr})
        try:
            resp = json.load(urllib.request.urlopen(req))
        except urllib.error.HTTPError as e:
            resp = json.load(e)
    except urllib.error.HTTPError as e:
        print(f"server returned {e.code}: {e.read().decode(errors='replace')[:500]}", file=sys.stderr)
        return 1
    except urllib.error.URLError as e:
        print(f"cannot reach the interpctl server at {url}: {e.reason} (is it running? INTERPCTL_URL set?)", file=sys.stderr)
        return 3
    if resp.get("ok"):
        if save_to and isinstance(resp["result"], dict) and "files_b64" in resp["result"]:
            _save_files(resp["result"], save_to)
        print(json.dumps(resp["result"], separators=(",", ":")))
        return 0
    print(json.dumps(resp, indent=1), file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
