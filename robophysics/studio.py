"""Start or stop the local RoboPhysics viewer from a source checkout."""

import argparse
import hashlib
import http.client
import json
import os
import signal
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from uuid import uuid4

from .viewer import _server, record


def _revision():
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in [
        root / "viewer.py",
        root / "tasks.py",
        root / "assemblies.py",
        *sorted((root / "tasks_data").glob("*.json")),
        *sorted((root / "viewer_data").glob("*")),
    ]:
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _live(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", "/api/app")
        response = conn.getresponse()
        data = json.loads(response.read(8192)) if response.status == 200 else None
        if isinstance(data, dict) and data.get("product") == "robophysics":
            return data
    except (OSError, ValueError, http.client.HTTPException):
        pass
    finally:
        conn.close()
    return None


def _stop(port, receipt, live):
    try:
        saved = json.loads(receipt.read_text())
    except (OSError, ValueError):
        saved = None
    if (
        not live
        or live != saved
        or live.get("checkout") != str(Path.cwd())
        or type(live.get("pid")) is not int
        or live["pid"] <= 1
        or not live.get("instance")
        or _live(port) != live
    ):
        raise ValueError("No matching managed RoboPhysics server. No process was stopped.")
    os.kill(live["pid"], signal.SIGTERM)
    for _ in range(60):
        time.sleep(0.05)
        if _live(port) != live:
            return
    raise ValueError("RoboPhysics is still stopping.")


def _launch(port, folder, receipt):
    uid = uuid4().hex
    log = folder / f"server-{port}.log"
    with log.open("a") as stream:
        child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "robophysics.studio",
                "--port",
                str(port),
                "--foreground",
                "--no-browser",
                "--instance",
                uid,
            ],
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and child.poll() is None:
            live = _live(port)
            if live and live.get("instance") == uid and live.get("pid") == child.pid:
                tmp = receipt.with_suffix(f".{uid}.tmp")
                tmp.write_text(json.dumps(live))
                tmp.replace(receipt)
                return child
            time.sleep(0.1)
        raise ValueError(f"Could not start RoboPhysics on port {port}. See {log}")
    except BaseException:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=5)
        raise


def _start(args):
    if args.check:
        data = record("gripper", [[4.0]] * 3)
        if not data["frames"][-1]["success"]:
            raise ValueError("Gripper contact check failed")
        print("RoboPhysics gripper contact check passed.")
        return
    url = f"http://127.0.0.1:{args.port}/"

    def announce():
        print(f"RoboPhysics Studio\n{url}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)

    if args.foreground:
        identity = {
            "product": "robophysics",
            "checkout": str(Path.cwd()),
            "revision": _revision(),
            "instance": args.instance,
            "pid": os.getpid(),
        }
        with _server("gripper", None, 42, args.port, identity=identity) as server:
            announce()
            server.serve_forever()
        return
    # Only the Makefile's Unix background lifecycle needs an advisory file lock.
    import fcntl

    folder = Path("runs/studio")
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / f"server-{args.port}.json"
    with (folder / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        live = _live(args.port)
        if args.stop:
            _stop(args.port, receipt, live)
            print(f"Stopped RoboPhysics on port {args.port}.")
            return
        if live and live.get("checkout") != str(Path.cwd()):
            raise ValueError(f"Another checkout is running at {url}")
        if live and live.get("revision") != _revision():
            _stop(args.port, receipt, live)
            live = None
        if not live:
            _launch(args.port, folder, receipt)
    announce()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--instance", help=argparse.SUPPRESS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--foreground", action="store_true")
    modes.add_argument("--stop", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a port from 1024 through 65535")
    try:
        _start(args)
    except KeyboardInterrupt:
        return
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
