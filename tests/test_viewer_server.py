import json
import socket
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from robophysics.studio import _launch, _live, _stop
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
