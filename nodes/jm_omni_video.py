"""Optional Gemini Omni video node. Never reuse the Google node's credentials."""

from decimal import Decimal
import json
import os
from pathlib import Path
import re
import tempfile
import time

import httpx


BASE = "https://api.deftrouter.com/v1/videos"
MODEL = "google-gemini-omni-1.2-flash"


def output_dir():
    from .utils import get_output_dir
    return Path(get_output_dir())


def read_json(response):
    response.raise_for_status()
    data = json.loads(response.content, parse_float=Decimal)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


def retrieve(client, job):
    try:
        for _ in range(60):
            result = read_json(client.get(job))
            if result.get("id", job) != job or result.get("model", MODEL) != MODEL:
                raise ValueError("Mismatched video")
            status = result["status"]
            if status == "completed":
                break
            if status == "failed":
                raise RuntimeError(f"Video {job} failed. Check Task Logs.")
            if status not in ("queued", "in_progress"):
                raise ValueError("Unexpected video status")
            time.sleep(10)
        else:
            raise RuntimeError(f"Video {job} is still running. Use resume with this video_id.")

        with client.stream("GET", f"{job}/content") as response:
            response.raise_for_status()
            if response.status_code != 200:
                raise ValueError("Expected the full video")
            with tempfile.NamedTemporaryFile(dir=output_dir(), suffix=".mp4", delete=False) as clip:
                try:
                    for chunk in response.iter_bytes():
                        clip.write(chunk)
                    clip.seek(0)
                    if clip.read(8)[4:] != b"ftyp":
                        raise ValueError("Missing MP4 header")
                except BaseException:
                    clip.close()
                    Path(clip.name).unlink(missing_ok=True)
                    raise
                return clip.name
    except (httpx.HTTPError, OSError, ValueError, KeyError):
        raise RuntimeError(f"Could not retrieve video {job}. Use resume with this video_id.") from None


class JMOmniVideo:
    CATEGORY = "JM-Gemini"
    FUNCTION = "generate"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_path", "video_id", "quoted_usd")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "action": (["quote", "generate", "resume"],),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "duration": ("INT", {"default": 10, "min": 3, "max": 15}),
                "resolution": (["720p", "360p"],),
                "aspect_ratio": (["16:9", "9:16"],),
                "max_quote_usd": ("FLOAT", {"default": 0.0, "min": 0.0, "step": 0.01}),
                "take_id": ("STRING", {"default": ""}),
                "video_id": ("STRING", {"default": ""}),
            },
            "optional": {"first_frame_id": ("STRING", {"default": ""})},
        }

    def generate(self, action, prompt, duration, resolution, aspect_ratio,
                 max_quote_usd, take_id, video_id, first_frame_id=""):
        key = os.environ.get("JM_DEFTROUTER_API_KEY")
        if not key:
            raise ValueError("Set JM_DEFTROUTER_API_KEY on the ComfyUI host.")
        with httpx.Client(base_url=BASE, timeout=60, follow_redirects=False,
                          headers={"Authorization": f"Bearer {key}"}) as client:
            if action == "resume":
                if not re.fullmatch(r"[A-Za-z0-9_-]+", video_id):
                    raise ValueError("Resume needs a video_id from the original job.")
                return retrieve(client, video_id), video_id, ""
            if action not in ("quote", "generate") or video_id or not prompt.strip():
                raise ValueError("Use resume for an existing video, or enter a new prompt.")
            cap = Decimal(str(max_quote_usd))
            if action == "generate" and (not cap.is_finite() or cap <= 0 or
                                         not re.fullmatch(r"[A-Za-z0-9_-]{1,191}", take_id)):
                raise ValueError("Set a positive quote limit and a unique take_id.")
            body = {"model": MODEL, "prompt": prompt, "duration": duration,
                    "resolution": resolution, "aspect_ratio": aspect_ratio}
            if first_frame_id:
                if not re.fullmatch(r"file_[A-Za-z0-9_-]+", first_frame_id):
                    raise ValueError("Use an uploaded image file ID for the first frame.")
                body["frame_images"] = [{"type": "image_url", "frame_type": "first_frame",
                                         "image_url": {"url": first_frame_id}}]
            try:
                quote = read_json(client.post("quote", json=body))
                usd = quote.get("usd")
                if (type(usd) not in (int, Decimal) or not Decimal(usd).is_finite() or usd <= 0
                        or quote.get("model") != MODEL or quote.get("seconds") != duration):
                    raise ValueError("Invalid quote")
            except (httpx.HTTPError, ValueError):
                raise RuntimeError("Could not verify the quote. No video submitted.") from None
            if action == "quote":
                return "", "", str(usd)
            if usd > cap:
                raise RuntimeError(f"Quote of USD {usd} exceeds the limit. No video submitted.")

            try:
                created = read_json(client.post(BASE, json=body, headers={"Idempotency-Key": take_id}))
                job = created.get("id")
                if not isinstance(job, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", job):
                    raise ValueError("Missing video ID")
            except (httpx.HTTPError, ValueError):
                raise RuntimeError("Submission unconfirmed. Check Task Logs before retrying.") from None
            return retrieve(client, job), job, str(usd)
