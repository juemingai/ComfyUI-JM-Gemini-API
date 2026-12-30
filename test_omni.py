"""Run with python -m unittest test_omni. All HTTP is mocked."""

import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx


source = Path(__file__).resolve().parent / "nodes" / "jm_omni_video.py"
spec = importlib.util.spec_from_file_location("omni", source)
omni = importlib.util.module_from_spec(spec)
spec.loader.exec_module(omni)


class OmniTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.calls = []
        self.responses = []
        self.args = dict(action="quote", prompt="  Bonjour 世界 🎬 " * 180,
                         duration=7, resolution="360p", aspect_ratio="9:16",
                         max_quote_usd=0.20, take_id="scene-2-take-1", video_id="")
        self.quote = {"usd": 0.133, "model": omni.MODEL, "seconds": 7}
        self.mp4 = b"\x00\x00\x00\x18ftypmp42" + bytes(24)
        self.node = omni.JMOmniVideo()

    def handle(self, request):
        self.calls.append(request)
        reply = self.responses.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(200, json=reply)

    def run_node(self, **overrides):
        client = httpx.Client(base_url=omni.BASE, transport=httpx.MockTransport(self.handle))
        with patch.dict(os.environ, {"JM_DEFTROUTER_API_KEY": "fixture"}, clear=True), \
                patch.object(omni, "output_dir", return_value=Path(self.tmp.name)), \
                patch.object(omni.httpx, "Client", return_value=client), \
                patch.object(omni.time, "sleep"):
            return self.node.generate(**{**self.args, **overrides})

    def test_quote_first_and_budget(self):
        self.responses = [self.quote, self.quote, {"usd": -1}]
        self.assertEqual(self.run_node(), ("", "", "0.133"))
        for cap in [0.12, 1]:
            with self.assertRaises(RuntimeError):
                self.run_node(action="generate", max_quote_usd=cap)
        self.assertEqual([r.url.path for r in self.calls], ["/v1/videos/quote"] * 3)

    def test_same_payload_one_submission(self):
        self.responses = [self.quote, {"id": "job_1"}, {"status": "in_progress"},
                          {"status": "completed"}, httpx.Response(200, content=self.mp4)]
        path, job, price = self.run_node(action="generate", first_frame_id="file_test")
        self.assertEqual((job, price, Path(path).read_bytes()), ("job_1", "0.133", self.mp4))
        quote, create, *reads = self.calls
        self.assertEqual(str(quote.url), "https://api.deftrouter.com/v1/videos/quote")
        self.assertEqual(str(create.url), "https://api.deftrouter.com/v1/videos")
        self.assertEqual(quote.content, create.content)
        self.assertEqual(json.loads(create.content), {
            "model": omni.MODEL, "prompt": self.args["prompt"], "duration": 7,
            "resolution": "360p", "aspect_ratio": "9:16",
            "frame_images": [{"type": "image_url", "frame_type": "first_frame",
                              "image_url": {"url": "file_test"}}],
        })
        self.assertEqual(create.headers["Idempotency-Key"], self.args["take_id"])
        self.assertEqual([r.method for r in reads], ["GET", "GET", "GET"])
        self.assertEqual(reads[-1].url.path, "/v1/videos/job_1/content")

    def test_ambiguous_create_does_not_retry(self):
        self.responses = [self.quote, httpx.ReadTimeout("lost reply")]
        with self.assertRaisesRegex(RuntimeError, "Task Logs"):
            self.run_node(action="generate")
        self.assertEqual(len(self.calls), 2)

    def test_resume_only_reads_and_cleans_partial_files(self):
        self.responses = [{"status": "completed"}, httpx.Response(200, content=b"not a video"),
                          {"status": "completed"}, httpx.Response(200, content=self.mp4)]
        with self.assertRaisesRegex(RuntimeError, "job_2"):
            self.run_node(action="resume", video_id="job_2")
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])
        path, job, _ = self.run_node(action="resume", video_id="job_2")
        self.assertEqual((Path(path).read_bytes(), job), (self.mp4, "job_2"))
        self.assertTrue(all(r.method == "GET" for r in self.calls))

    def test_no_accidental_new_job(self):
        for args in [dict(action="resume"), dict(action="resume", video_id="../"),
                     dict(action="generate", video_id="job_1"), dict(action="generate", take_id="")]:
            with self.assertRaises(ValueError):
                self.run_node(**args)
        self.assertFalse(self.calls)

    def test_missing_key_never_uses_google_credentials(self):
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "fixture"}, clear=True), \
                patch.object(omni.httpx, "Client") as client:
            with self.assertRaises(ValueError):
                self.node.generate(**self.args)
            client.assert_not_called()

    def test_failed_or_interrupted_poll_cannot_create(self):
        for reply in [{"status": "failed"}, httpx.ReadTimeout("offline"),
                      httpx.Response(302, headers={"location": "https://example.org/"})]:
            self.responses = [reply]
            with self.assertRaisesRegex(RuntimeError, "job_3"):
                self.run_node(action="resume", video_id="job_3")
        self.assertEqual([r.method for r in self.calls], ["GET"] * 3)

    def test_poll_budget_returns_a_recoverable_id(self):
        self.responses = [{"status": "queued"}] * 60
        with self.assertRaisesRegex(RuntimeError, "job_4"):
            self.run_node(action="resume", video_id="job_4")
        self.assertEqual(len(self.calls), 60)
