"""
sfx/providers/gemini.py

Implements SFXProvider using Gemini's video understanding.
Uploads a video file, waits for Google to finish processing it,
then asks Gemini to identify moments where a sound effect should
be triggered, with timestamps and suggested SFX type.

Mirrors analysis/providers/gemini.py's upload/poll/generate pattern.
"""

import json
import time

from google import genai
from google.genai import types

from core.config import settings

with open("/projects/content-engine/prompts/sfx_prompt.txt", "r", encoding="utf-8") as f:
    SFX_PROMPT = f.read()


class GeminiSFXProvider:
    """Implements the SFXProvider protocol from core/interfaces.py."""

    def __init__(self):
        self.client = genai.Client(api_key=settings.GEMINI_API_KEY)

    def detect_sfx_moments(self, video_path: str) -> dict:
        video_file = self.client.files.upload(file=video_path)

        # google processes the upload asynchronously - poll until ready
        while video_file.state.name == "PROCESSING":
            print("Waiting for video to finish processing...")
            time.sleep(3)
            video_file = self.client.files.get(name=video_file.name)

        if video_file.state.name == "FAILED":
            raise RuntimeError(f"Gemini failed to process video: {video_path}")

        # ask Gemini to identify SFX moments, requesting JSON back directly
        response = self.client.models.generate_content(
            model=settings.GEMINI_SFX_MODEL,
            contents=[video_file, SFX_PROMPT],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )

        return json.loads(response.text)