"""
scripting/providers/gemini.py

Implements ScriptProvider using Gemini. Takes the structured analysis
dict produced by GeminiAnalysisProvider and generates a single narration
script - the best one, not a menu of options.

This is a text-only call (no video upload needed here) - the video's
already been distilled into the analysis dict, so Gemini reasons over
that instead of re-watching the clip.
"""

import json

from google import genai
from google.genai import types

from core.config import settings

SCRIPT_PROMPT_TEMPLATE = """
You are writing a short narration script for a faceless YouTube Short.
Here is structured analysis of the source video clip:

{analysis_json}

Internally consider a few different angles this clip could be narrated
from (e.g. emotional, humorous, curiosity-driven) - but do not show your
reasoning. Pick the single strongest angle for this specific clip and
write only that version.

Return ONLY a JSON object with exactly these fields:

{{
  "angle": "which angle you chose and why, one short phrase",
  "hook": "the first line, must grab attention in under 3 seconds",
  "narration": "the full narration script, written to be read aloud",
  "estimated_duration_seconds": a number,
  "structure": {{
    "setup": "one short phrase describing the setup beat",
    "build_up": "one short phrase describing the build-up beat",
    "payoff": "one short phrase describing the payoff beat"
  }}
}}

Return ONLY the JSON object, no other text.
"""


class GeminiScriptProvider:
    """Implements the ScriptProvider protocol from core/interfaces.py."""

    def __init__(self):
        self.client = genai.Client(api_key=settings.GEMINI_API_KEY)

    def generate_script(self, analysis: dict) -> dict:
        # Embed the analysis dict as JSON text inside the prompt string,
        # so Gemini can reason over it directly - no video re-upload needed.
        prompt = SCRIPT_PROMPT_TEMPLATE.format(
            analysis_json=json.dumps(analysis, indent=2)
        )

        response = self.client.models.generate_content(
            model=settings.GEMINI_SCRIPT_MODEL,
            contents=[prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )

        return json.loads(response.text)