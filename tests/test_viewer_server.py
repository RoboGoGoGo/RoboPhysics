import json
import socket
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from robophysics.studio import _launch, _live, _stop
from robophysics.tasks import EXAMPLES, example
from robophysics.viewer import _server


class LocalViewerTests(unittest.TestCase):
    def test_loopback_and_same_origin_controls(self):
        with _server("gripper", None, 42, 0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            port = server.server_port

            def fetch(host, origin=None):
                conn = HTTPConnection("127.0.0.1", port, timeout=15)
                try:
                    if origin:
                        headers = {
                            "Host": host,
                            "Content-Type": "application/json",
                            "Origin": origin,
                        }
                        conn.request(
                            "POST", "/run", '{"name":"gripper","actions":[[4],[4],[4]]}', headers
                        )
                    else:
                        conn.request("GET", "/", headers={"Host": host})
                    res = conn.getresponse()
                    return res.status, res.read()
                finally:
                    conn.close()

            try:
                for host in (f"localhost:{port}", f"127.0.0.1:{port}"):
                    status, page = fetch(host)
                    self.assertEqual(status, 200)
                    self.assertIn(b"RoboPhysics", page)
                    self.assertNotIn(b"RoboScenario", page)
                    status, body = fetch(host, "http://" + host)
                    self.assertEqual(status, 200)
                    self.assertTrue(json.loads(body)["frames"][-1]["success"])
                    self.assertEqual(fetch(host, "https://example.org")[0], 403)
                self.assertEqual(fetch(f"localhost:{port + 1}")[0], 404)
                self.assertEqual(fetch(f"attacker.invalid:{port}")[0], 404)
                self.assertEqual(fetch(f"localhost:{port}", f"http://127.0.0.1:{port}")[0], 403)
            finally:
                server.shutdown()
                thread.join(timeout=5)

    def test_studio_serves_real_previews_and_independent_replays(self):
        identity = {"product": "robophysics"}
        with _server("gripper", None, 42, 0, identity=identity) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def page(path, expected=200):
                conn = HTTPConnection("127.0.0.1", server.server_port, timeout=15)
                try:
                    conn.request("GET", path)
                    res = conn.getresponse()
                    self.assertEqual(res.status, expected)
                    body = res.read()
                    if expected == 200 and path.startswith("/preview/"):
                        self.assertEqual(res.getheader("Content-Type"), "image/jpeg")
                        self.assertTrue(body.startswith(b"\xff\xd8") and body.endswith(b"\xff\xd9"))
                        return
                    if expected == 200:
                        payload = body.split(b'type="application/json">')[1].split(b"</script>")[0]
                        return json.loads(payload)
                finally:
                    conn.close()

            try:
                gallery = page("/")
                self.assertEqual(gallery, page("/library"))
                self.assertEqual([row["example"] for row in gallery], list(EXAMPLES))
                for item in gallery:
                    self.assertEqual(len(item["frames"]), 1)
                    self.assertEqual(item["seed"], 42)
                    self.assertTrue(0 <= item["previewStep"] <= item["steps"])
                    page(f"/preview/{item['example']}.jpg")
                    self.assertEqual(item["frames"][0]["step"], 0)
                for path in ["/preview/unknown.jpg", "/preview/../viewer.py", "/preview/frames.json"]:
                    page(path, 404)
                for name in ["gripper", "button"]:
                    data = page("/scene/" + name)
                    self.assertEqual(data["scenes"], list(EXAMPLES))
                    run = data["run"]
                    self.assertEqual(run["example"], name)
                    self.assertEqual(run["frames"][0], gallery[EXAMPLES.index(name)]["frames"][0])
                    self.assertEqual(len(run["frames"]), run["steps"] + 1)
                    self.assertTrue(run["frames"][-1]["success"])
                    self.assertNotIn("run", data["comparison"])
                    self.assertEqual(len(data["comparison"]["actions"]), run["steps"])
                for path in ["/scene/", "/scene/custom", "/scene/../door", "/scene/unknown"]:
                    page(path, 404)
            finally:
                server.shutdown()
                thread.join(timeout=5)

    def test_custom_scene_does_not_inherit_builtin_illustration(self):
        config = example("gripper")
        config["max_steps"] = 2
        with _server(config, None, 1, 0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for path in ["/", "/library", "/scene/gripper"]:
                    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
                    try:
                        conn.request("GET", path)
                        res = conn.getresponse()
                        self.assertEqual(res.status, 200 if path == "/" else 404)
                        if path == "/":
                            body = res.read()
                            data = json.loads(
                                body.split(b'type="application/json">')[1].split(b"</script>")[0]
                            )
                            self.assertEqual(data["scenes"], ["custom"])
                            self.assertIsNone(data["run"]["example"])
                            self.assertNotIn("comparison", data)
                    finally:
                        conn.close()
            finally:
                server.shutdown()
                thread.join(timeout=5)

    def test_background_server_and_stale_receipt(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            receipt = folder / "studio.json"
            child = _launch(port, folder, receipt)
            saved = json.loads(receipt.read_text())
            try:
                self.assertEqual(_live(port), saved)
                self.assertEqual(saved["product"], "robophysics")
                with patch("robophysics.studio.os.kill") as kill:
                    with self.assertRaisesRegex(ValueError, "No matching managed"):
                        _stop(port, receipt, {**saved, "instance": "old"})
                    kill.assert_not_called()
            finally:
                _stop(port, receipt, saved)
                child.wait(timeout=5)
            self.assertIsNone(_live(port))
