"""
Implements AnalysisProvider using Gemini's video understanding.
Uploads a video file, waits for Google to finish processing it,
then asks Gemini to describe it as structured JSON.
"""

import json
import time

from google import genai
from google.genai import types

from core.config import settings

ANALYSIS_PROMPT = """
Analyze this video and describe it as JSON with exactly these fields:

{
  "subjects": ["list", "of", "main", "subjects/objects"],
  "actions": ["list", "of", "actions", "happening"],
  "setting": "short description of location/environment",
  "tone": ["list", "of", "descriptive", "tone", "words"],
  "story_structure": {
    "setup": true or false,
    "build_up": true or false,
    "payoff": true or false
  },
  "potential_emotional_peak": "the single most striking moment, described in one sentence",
  "summary": "2-3 sentence summary of the whole clip"
}

Return ONLY the JSON object, no other text.
"""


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

        # response.text is a JSON string - parse it into a real dict
        return json.loads(response.text)