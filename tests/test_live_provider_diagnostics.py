import json
import os
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app import llm, main


class LiveDiagnostics(unittest.TestCase):
    client = TestClient(main.app)

    def test_provider_failures(self):
        secret = "do-not-log-this"
        for status, code, count in [(401, "upstream_auth", 1), (403, "upstream_auth", 1),
                                    (404, "upstream_not_found", 1), (429, "upstream_rate_limited", 3),
                                    (500, "upstream_unavailable", 3)]:
            with self.subTest(status=status), patch.dict(os.environ, {"W2R_ALLOW_PRIVATE_LIVE": "1"}), patch.object(llm, "API_KEY", "dummy"), patch.object(llm.time, "sleep"), patch.object(llm.httpx, "post", return_value=httpx.Response(status, text=secret)) as post, self.assertLogs(main.LOG, "WARNING") as log:
                result = self.client.post("/api/analyze", data={"sample": "board_rooms"})
                self.assertEqual(result.status_code, 503)
                self.assertIn("/review", result.text)
                self.assertEqual(post.call_count, count)
                self.assertIn(f"code={code} upstream_status={status}", log.output[0])
                self.assertNotIn(secret, result.text + " ".join(log.output))

    def test_missing_key_does_not_call_network(self):
        with patch.dict(os.environ, {"W2R_ALLOW_PRIVATE_LIVE": "1"}), patch.object(llm, "API_KEY", " "), patch.object(llm.httpx, "post") as post, self.assertLogs(main.LOG, "WARNING") as log:
            result = self.client.post("/api/analyze", data={"sample": "board_rooms"})
            self.assertEqual(result.status_code, 503)
            self.assertIn("missing_api_key", log.output[0])
            post.assert_not_called()

    def test_invalid_upstream_envelope_and_graph(self):
        for upstream, code in [(httpx.Response(200, text="not json"), "upstream_invalid_response"),
                               (httpx.Response(200, json={"choices": [{"message": {"content": "not a graph"}}]}), "upstream_invalid_graph")]:
            with self.subTest(code=code), patch.dict(os.environ, {"W2R_ALLOW_PRIVATE_LIVE": "1"}), patch.object(llm, "API_KEY", "dummy"), patch.object(llm.httpx, "post", return_value=upstream) as post, self.assertLogs(main.LOG, "WARNING") as log:
                result = self.client.post("/api/analyze", data={"sample": "board_rooms"})
                self.assertEqual(result.status_code, 502)
                self.assertIn(code, log.output[0])
                self.assertEqual(post.call_count, 1)

    def test_invalid_image_is_a_client_error(self):
        with patch.dict(os.environ, {"W2R_ALLOW_PRIVATE_LIVE": "1"}), patch.object(llm.httpx, "post") as post:
            result = self.client.post("/api/analyze", files={"file": ("bad.jpg", b"not an image", "image/jpeg")})
            self.assertEqual(result.status_code, 422)
            post.assert_not_called()

    def test_public_review_still_works_without_provider(self):
        with patch.dict(os.environ, {"W2R_ALLOW_PRIVATE_LIVE": "0"}), patch.object(llm.httpx, "post") as post:
            self.assertEqual(self.client.get("/").status_code, 200)
            self.assertEqual(self.client.post("/api/analyze", data={"sample": "board_rooms"}).status_code, 403)
            recorded = self.client.get("/api/review/room-booking").json()
            self.assertEqual(recorded["mode"], "recorded")
            self.assertIn("payments", json.dumps(recorded["summary"]).lower())
            post.assert_not_called()
