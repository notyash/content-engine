"""
analysis/providers/gemini.py

Implements AnalysisProvider using Gemini's video understanding.
Uploads a video file, waits for Google to finish processing it,
then asks Gemini to describe it as structured JSON.
"""

import json
import subprocess
import time

from google import genai
from google.genai import types

from core.config import settings

with open("/projects/content-engine/prompts/analysis_prompt.txt", "r", encoding="utf-8") as f:
    ANALYSIS_PROMPT = f.read()


def _get_video_duration_seconds(video_path: str) -> float:
    """Get the exact video duration via ffprobe - deterministic, not an
    LLM guess. This is what the script prompt will use to constrain
    narration length, instead of Gemini's own (unreliable) estimate."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json", video_path,
        ],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


class GeminiAnalysisProvider:
    """Implements the AnalysisProvider protocol from core/interfaces.py."""

    def __init__(self):
        self.client = genai.Client(api_key=settings.GEMINI_API_KEY)

    def analyze(self, video_path: str) -> dict:
        video_file = self.client.files.upload(file=video_path)

        # google processes the upload asynchronously - poll until ready
        while video_file.state.name == "PROCESSING":
            print("Waiting for video to finish processing...")
            time.sleep(3)
            video_file = self.client.files.get(name=video_file.name)

        if video_file.state.name == "FAILED":
            raise RuntimeError(f"Gemini failed to process video: {video_path}")

        # ask Gemini to analyze it, requesting JSON back directly
        response = self.client.models.generate_content(
            model=settings.GEMINI_ANALYSIS_MODEL,
            contents=[video_file, ANALYSIS_PROMPT],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )

        analysis = json.loads(response.text)

        # Deterministic ground truth, not something Gemini gets to guess.
        # This is what scripting/providers/gemini.py uses to constrain
        # narration length against the actual clip.
        analysis["video_duration_seconds"] = _get_video_duration_seconds(video_path)

        return analysis