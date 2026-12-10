import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class Server:
    def __init__(self, server):
        self.server = server
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(self, path, payload, origin=True):
        headers = {"Content-Type": "application/json"}
        if origin:
            headers["Origin"] = self.base
        request = Request(self.base + path, data=json.dumps(payload).encode(), headers=headers)
        with urlopen(request, timeout=300) as response:
            return json.load(response)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class ServeAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from serve_app import make_server

        cls.server = Server(make_server(0))

    @classmethod
    def tearDownClass(cls):
        cls.server.close()

    def test_opencv_build_is_served_on_both_paths(self):
        for path in ("/trial-opencv.js", "/eval-assets/opencv.js"):
            with urlopen(self.server.base + path, timeout=60) as response:
                self.assertEqual(response.status, 200)
                self.assertGreater(int(response.headers["Content-Length"]), 1_000_000)

    def test_ui_page_is_served(self):
        with urlopen(self.server.base + "/index-python-photo-geometry.html", timeout=60) as response:
            self.assertIn(b"app.js?v=1", response.read())

    def test_cross_origin_unknown_and_evaluation_routes_are_refused(self):
        request = Request(
            self.server.base + "/api/locate-sensor",
            data=b"{}",
            headers={"Content-Type": "application/json", "Origin": "http://evil.example"},
        )
        with self.assertRaises(HTTPError) as caught:
            urlopen(request, timeout=30)
        self.assertEqual(caught.exception.code, 403)
        for path in ("/api/read-pair", "/api/evaluation-results"):
            with self.assertRaises(HTTPError) as caught:
                self.server.post(path, {})
            self.assertEqual(caught.exception.code, 404)
        with self.assertRaises(HTTPError) as caught:
            urlopen(self.server.base + "/eval-assets/cases.json", timeout=30)
        self.assertEqual(caught.exception.code, 404)

    def test_bad_payload_is_rejected_not_crashed(self):
        answer = self.server.post("/api/read-pair-h2-consensus", dict(initial="not base64!", reaction="x"))
        self.assertEqual(answer["status"], "rejected")
        answer = self.server.post(
            "/api/read-pair-h2-consensus", dict(evaluation_mode="holdout", initial="", reaction="")
        )
        self.assertEqual(answer["status"], "rejected")


if __name__ == "__main__":
    unittest.main()
