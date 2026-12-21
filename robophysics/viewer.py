"""Inspect a physical task in the browser or write a portable, offline 3D replay."""

import argparse
import json
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import Lock

import numpy as np

from . import make
from .camera import Pinhole
from .experiments import ExperimentBatch
from .task_config import host
from .tasks import EXAMPLES
from .world_camera import WorldCamera


def _mesh(camera):
    # Parts of the same fixture share a transform. Pack each frame just once.
    meshes = []
    for name, index in camera.instances.items():
        vertices = np.flatnonzero(camera._frames == index)
        faces = camera._faces[camera._labels == index]
        meshes.append(
            {
                "name": name,
                "xyz": camera._vertices[vertices].round(9).ravel().tolist(),
                "faces": np.searchsorted(vertices, faces).ravel().tolist(),
            }
        )
    return meshes


def _sample(camera, state, reward, info, action):
    world = camera.env
    offsets, rotations = camera._poses(0)
    contacts = []
    from .sensors import _impacts

    for a, b, point, _, impulses, _ in _impacts(world):
        impulse = host(impulses[0])
        if np.any(impulse):
            contacts.append(
                {
                    "a": a,
                    "b": b,
                    "point": host(point[0]).tolist(),
                    "force": (impulse / world.dt).tolist(),
                }
            )
    return {
        **info,
        "state": state.tolist(),
        "reward": reward,
        "action": action,
        "poses": np.concatenate([offsets, rotations.reshape(len(offsets), 9)], axis=1)[1:].tolist(),
        "contacts": contacts,
    }


# Initial input, optionally followed by a second input at a control step.
_DEMOS = {
    "team_push": ([1, 1],),
    "panda_reach": ([1],),
    "scara_transfer": ([1],),
    "heatprobe": ([12],),
    "insulation": ([6],),
    "scanheat": ([32],),
    "fin": ([180],),
    "cutout": ([1.2],),
    "heatbend": ([8],),
    "heatgrip": ([6],),
    "brakeheat": ([40],),
    "touchjet": ([0.85],),
    "twistflow": ([0.85],),
    "deflector": ([0.8],),
    "hammer": ([0.8],),
    "softscale": ([7],),
    "splashpad": ([0.82],),
    "wetbeam": ([1.05],),
    "wetpaddle": ([0.36],),
    "airlift": ([65],),
    "airclamp": ([72],),
    "vacuum": ([72],),
    "meterout": ([55],),
    "tandem": ([14],),
    "airspring": ([14],),
    "compressor": ([52],),
    "cushion": ([45],),
    "forcehold": ([16, 2.5],),
    "relax": ([12],),
    "hysteresis": ([16],),
    "twistrate": ([40],),
    "creep": ([3.5],),
    "ringdown": ([0.25],),
    "rebound": ([0.5],),
    "recovery": ([3.5],),
    "differential": ([2.1, 3.4],),
    "servo": ([48, 0.45],),
    "reaction": ([2.2],),
    "winch": ([3.6],),
    "voicecoil": ([2.6],),
    "motor": ([5],),
    "generator": ([0.13],),
    "regen": ([0.4],),
    "absorber": ([4],),
    "isolation": ([7],),
    "beats": ([2],),
    "torsion": ([0.032],),
    "resonance": ([4],),
    "shock": ([2.5],),
    "rocking": ([0.75],),
    "wave": ([0.05],),
    "entry": ([1.8],),
    "raft": ([0.55],),
    "oar": ([1.2],),
    "relay": ([1.6],),
    "jetspin": ([1.0],),
    "liftfilm": ([0.7],),
    "shield": ([1.05],),
    "waterbrake": ([6.4],),
    "pulley": ([0.11],),
    "sag": ([0.7],),
    "tow": ([0.47],),
    "pluck": ([0.8],),
    "drape": ([0.045],),
    "hoist": ([0.32],),
    "route": ([0.36],),
    "swing": ([1.3],),
    "pinch": ([0.75, 0.35],),
    "squeeze": ([15],),
    "buckle": ([0.24],),
    "indent": ([2],),
    "flexure": ([0.65],),
    "stiffening": ([30],),
    "shear": ([0.14],),
    "strike": ([1.8],),
    "sieve": ([12],),
    "hopper": ([0.14],),
    "mixer": ([0.26],),
    "pins": ([1.45],),
    "plow": ([0.34],),
    "penetration": ([0.13],),
    "avalanche": ([0.45],),
    "shaker": ([8],),
    "dam": ([9.81],),
    "slosh": ([4],),
    "jets": ([1.6],),
    "fountain": ([1.65],),
    "paddle": ([2.5],),
    "plunge": ([0.55],),
    "stir": ([11],),
    "cascade": ([1],),
    "curtain": ([3],),
    "hammock": ([0.7],),
    "fold": ([0.86],),
    "sail": ([6],),
    "napkin": ([0.5],),
    "beam": ([0.6],),
    "twist": ([4],),
    "foam": ([0.15],),
    "stretch": ([0.18],),
    "bounce": ([1.5],),
    "dominoes": ([0.06], 3, [0.0]),
    "friction": ([3.5], 2, [0.0]),
    "bowling": ([6], 4, [0.0]),
    "stack": ([7], 1, [0.0]),
    "tumble": ([0.003],),
    "ramp": ([0.2],),
    "button": ([1.2],),
    "station": ([0.6], 8, [-0.6]),
    "gripper": ([0.1], 8, [4.0]),
    "door": ([0.36],),
    "drawer": ([3.0],),
    "push": ([2.0],),
    "vacuum_pick": ([0.092, 50000],),
    "jaw_center": ([0.034],),
    "snap_strip": ([0.07],),
    "tripod_pick": ([0.012, 0.024, 0.024, 0.024], 9, [0.095, 0.024, 0.024, 0.024]),
    "team_lift": ([0.006, 0.045, 0.006, 0.045], 7, [0.099, 0.045, 0.099, 0.045]),
    "curved_pick": ([0.09, 65000],),
    "coil_lift": ([1.92],),
    "motor_lift": ([0.111],),
    "soft_landing": ([0.0], 11, [-2.04]),
    "conveyor": ([0.04],),
    "gantry": ([1.0, 0.0], 15, [1.0, 1.4]),
    "impact": ([0.7],),
    "pendulum": ([0.17658],),
    "press": ([0.024],),
    "release": ([5.0], 10, [-1.0]),
    "balance": ([-0.23544],),
    "burner": ([0.045],),
    "cart": ([2.1, 0.0],),
    "catch": ([3.0],),
    "fan": ([0.03],),
    "fridge": ([-0.4],),
    "gears": ([0.16],),
    "latch": ([1.0, 0.0], 6, [1.0, 2.0]),
    "launch": ([4.05],),
    "pump": ([0.084],),
    "tap": ([0.02], 23, [-0.02]),
    "turret": ([0.12, 0.0], 16, [0.12, 2.0]),
}


def _demo(name, batch, steps):
    if name not in _DEMOS:
        return [np.clip(0, batch.low, batch.high).tolist()] * steps
    demo = _DEMOS[name]
    if len(demo) == 1:
        return [demo[0]] * steps
    initial, change, final = demo
    return [initial if i < change else final for i in range(steps)]


# Each alternative replaces a single control channel. Other inputs, seed and
# sample times stay fixed. Most experiments simply halve the applied drive.
_ALTERNATIVES = {
    "team_push": ("Disable right gait", 1, 0),
    "panda_reach": ("Reach halfway", 0, 0.5),
    "scara_transfer": ("Hold start pose", 0, 0),
    "absorber": ("Try 3 Hz", 0, 3),
    "avalanche": ("Keep the gate shut", 0, 0),
    "button": ("Press with 2.3 N", 0, 2.3),
    "catch": ("Push with 0.5 N", 0, 0.5),
    "cushion": ("Close bleed valve", 0, 0),
    "cutout": ("Apply 1 V", 0, 1),
    "dam": ("Try lunar gravity", 0, 1.62),
    "differential": ("Match wheel voltages", 0, 3.4),
    "door": ("Try 0.09 N m", 0, 0.09),
    "drawer": ("Push with 0.6 N", 0, 0.6),
    "entry": ("Push with 0.4 N", 0, 0.4),
    "fin": ("Use passive cooling", 0, 0),
    "forcehold": ("Hold a fixed gap", 0, 0),
    "fridge": ("Try −0.08 N m", 0, -0.08),
    "gantry": ("Skip alignment", 0, 0),
    "gripper": ("Hold 0.1 N", 0, 0.1),
    "heatprobe": ("Match tip temperatures", 0, 0),
    "hopper": ("Keep the gate shut", 0, 0),
    "isolation": ("Try 3 Hz", 0, 3),
    "latch": ("Leave it latched", 0, 0),
    "meterout": ("Shut exhaust", 0, 0),
    "pinch": ("Grip with 0.2 N", 0, 0.2),
    "pins": ("Reverse acceleration", 0, -1.45),
    "pulley": ("Balance the loads", 0, 0),
    "push": ("Push with 0.28 N", 0, 0.28),
    "vacuum_pick": ("Vent the cup", 1, 0),
    "jaw_center": ("Stop before centering", 0, 0.019),
    "snap_strip": ("Limit press travel", 0, 0.01),
    "tripod_pick": ("Open the third finger", 3, 0),
    "team_lift": ("Leave the right pad open", 3, 0),
    "curved_pick": ("Reduce the pressure", 1, 5000),
    "coil_lift": ("Reduce the voltage", 0, 1),
    "motor_lift": ("Lower the target", 0, 0.055),
    "soft_landing": ("Use gravity alone", 0, 0),
    "ramp": ("Release the brake", 0, 0),
    "release": ("Keep gripping", 0, 5),
    "resonance": ("Try 6 Hz", 0, 6),
    "sag": ("Remove center load", 0, 0),
    "servo": ("Remove speed feedback", 1, 0),
    "sieve": ("Stop shaking", 0, 0),
    "slosh": ("Reverse acceleration", 0, -4),
    "softscale": ("Add 3 doses", 0, 3),
    "squeeze": ("Shorten by 5%", 0, 5),
    "stiffening": ("Shorten by 10%", 0, 10),
    "stir": ("Reverse rotation", 0, -11),
    "tap": ("Leave the tap open", 0, 0.02),
    "turret": ("Skip rotation", 0, 0),
}


def _comparison(run, *, offline=False):
    name = run["example"]
    actions = [list(f["action"]) for f in run["frames"][1:]]
    if name in _ALTERNATIVES:
        label, index, value = _ALTERNATIVES[name]
        for row in actions:
            row[index] = value
    else:
        # Preserve the timing and direction of the pulse or reversal.
        label, divisor = {
            "dominoes": ("Pulse at 0.01 N m", 6),
            "station": ("Try ¼ torque", 4),
        }.get(name, ("Try half input", 2))
        for row in actions:
            row[0] /= divisor
    if offline:
        return {"label": label, "run": record(name, actions, seed=run["seed"])}
    return {"label": label, "actions": actions}


def record(task="door", actions=None, *, seed=0):
    """Run a scene with one action vector per control interval, including frame zero."""
    return _trajectory(task, actions, seed, preview=False)


def _trajectory(task, actions, seed, *, preview):
    env = make(task, seed=seed)
    batch = env.batch
    if actions is None:
        actions = _demo(task if isinstance(task, str) else None, batch, env.config.max_steps)
    controls = np.asarray(actions)
    if (
        controls.dtype.kind not in "iuf"
        or controls.ndim != 2
        or controls.shape[1] != len(batch.low)
        or not 1 <= len(controls) <= env.config.max_steps
    ):
        raise ValueError("Provide one action vector per step within the task horizon")
    state, info = env.reset()
    if isinstance(batch, ExperimentBatch):
        lane = batch.lanes[0]
        meshes = [p.mesh() for p in lane.parts]
        aliases, floor = {}, lane.floor

        def sample(state, reward, info, action):
            return {
                **info,
                **lane.geometry(),
                "state": state.tolist(),
                "reward": reward,
                "action": action,
            }
    else:
        world = batch.world
        camera = WorldCamera(world, Pinhole(64, 64, [1, -1, 1], [0, 0, 0]))
        meshes = _mesh(camera)
        aliases = {v: k for k, v in world.aliases.items()}
        floor = env.config.kwargs["scene"]["model"].get("floor")

        def sample(state, reward, info, action):
            return _sample(camera, state, reward, info, action)

    frames = [sample(state, None, info, None)]
    for action in controls[:0] if preview else controls:
        state, reward, _, _, info = env.step(action)
        frames.append(sample(state, reward, info, action.tolist()))
    return {
        "example": task if isinstance(task, str) else None,
        "steps": env.config.max_steps,
        "task": env.config.task,
        "instruction": env.config.instruction,
        "hz": env.config.control_hz,
        "seed": seed,
        "device": batch.device,
        "goal": batch.goal,
        "floor": floor,
        "names": batch.state_names,
        "actions": batch.action_names,
        "units": batch.units,
        "low": batch.low,
        "high": batch.high,
        "aliases": aliases,
        "mesh": meshes,
        "frames": frames,
    }


def _json(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":"))


def _html(template, script, data):
    root = files("robophysics").joinpath("viewer_data")

    def read(name):
        return root.joinpath(name).read_text(encoding="utf-8")

    # Embedded task names, instructions and labels are data even when the task is external.
    payload = _json(data).replace("<", "\\u003c")
    return (
        read(template)
        .replace("/* STYLE */", read("style.css"))
        .replace(
            "/* VIEWER */",
            "\n".join(read(name) for name in ("models.js", "water.js", "graphics.js", script)),
        )
        .replace("/* DATA */", payload)
    )


def _page(data, scenes=(), *, compare=False):
    payload = {"run": data, "scenes": scenes}
    if compare:
        payload["comparison"] = _comparison(data, offline=not scenes)
    return _html("index.html", "view.js", payload)


def _library(seed):
    # Keep real reset geometry for other seeds and the offline fallback.
    previews = [_trajectory(name, None, seed, preview=True) for name in EXAMPLES]
    if seed == 42:
        steps = json.loads(files("robophysics").joinpath("viewer_data/previews/frames.json").read_bytes())
        for item in previews:
            item["previewStep"] = steps[item["example"]]
    return _html("library.html", "library.js", previews)


def export(path, task="door", actions=None, *, seed=0, compare=False):
    """Write an offline replay, optionally with a matched trial of a built-in preset."""
    if compare and (actions is not None or not isinstance(task, str) or task not in _DEMOS):
        raise ValueError("Comparison requires a built-in example with its default controls")
    page = _page(record(task, actions, seed=seed), compare=compare)
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(page)


def _server(task, actions, seed, port, *, identity=None):
    choices = {name: name for name in EXAMPLES} if isinstance(task, str) else {"custom": task}
    cards = {f"/preview/{name}.jpg": f"{name}.jpg" for name in EXAMPLES}
    simulation = Lock()
    studio = identity is not None and isinstance(task, str)

    @lru_cache(maxsize=len(choices) + 2)
    def page_for(path):
        with simulation:
            if path == "/library" or (path == "/" and studio):
                return _library(seed).encode()
            if path == "/":
                data = record(task, actions, seed=seed)
            else:
                data = record(choices[path.removeprefix("/scene/")], seed=seed)
            compare = data["example"] in _DEMOS and (path != "/" or actions is None)
            return _page(data, list(choices), compare=compare).encode()

    # Preserve eager action and custom task validation on the CLI.
    page_for("/")

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body, mime):
            self.send_response(200)
            self.send_header("Content-Type", mime if mime == "image/jpeg" else mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def _host(self):
            hosts = self.headers.get_all("Host", [])
            if len(hosts) == 1 and hosts[0].lower() in addresses:
                return hosts[0].lower()
            return None

        def do_GET(self):
            if not self._host():
                return self.send_error(404)
            if self.path == "/api/app" and identity is not None:
                return self._send(_json(identity).encode(), "application/json")
            path = self.path.partition("?")[0]
            if isinstance(task, str) and path in cards:
                card = files("robophysics").joinpath("viewer_data/previews", cards[path])
                if card.is_file():
                    return self._send(card.read_bytes(), "image/jpeg")
                return self.send_error(404)
            if path == "/" or (
                isinstance(task, str)
                and (path == "/library" or path in {f"/scene/{k}" for k in choices})
            ):
                return self._send(page_for(path), "text/html")
            self.send_error(404)

        def do_POST(self):
            host = self._host()
            if (
                self.path != "/run"
                or not host
                or self.headers.get_all("Origin", []) != ["http://" + host]
                or self.headers.get_content_type() != "application/json"
                or len(self.headers.get_all("Content-Length", [])) != 1
                or "Transfer-Encoding" in self.headers
            ):
                return self.send_error(403)
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 4_000_000:
                    raise ValueError
                request = json.loads(self.rfile.read(n))
                selected = choices[request["name"]]
                with simulation:
                    result = record(selected, request.get("actions"), seed=seed)
                body = _json(result).encode()
            except (KeyError, TypeError, ValueError, ArithmeticError, RecursionError):
                return self.send_error(400, "Invalid scene or controls")
            self._send(body, "application/json")

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    addresses = {f"127.0.0.1:{server.server_port}", f"localhost:{server.server_port}"}
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scene", nargs="?", default="door", help=", ".join(EXAMPLES) + " or a task JSON path"
    )
    parser.add_argument("--actions", type=Path, help="JSON array of control vectors")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="write a standalone HTML replay and exit")
    parser.add_argument("--compare", action="store_true", help="include a second trial in --output")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        task = args.scene
        if task not in EXAMPLES:
            task = json.loads(Path(task).read_text(encoding="utf-8"))
            if not isinstance(task, dict):
                raise ValueError("Expected a JSON task object")
        actions = json.loads(args.actions.read_text(encoding="utf-8")) if args.actions else None
        if args.output:
            export(args.output, task, actions, seed=args.seed, compare=args.compare)
            return
        if args.compare:
            parser.error("--compare requires --output")
        with _server(task, actions, args.seed, args.port) as server:
            url = f"http://127.0.0.1:{server.server_port}/"
            print(f"RoboPhysics viewer at {url}   Ctrl+C to exit", flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
