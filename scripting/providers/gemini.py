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


with open("/projects/content-engine/prompts/script_prompt.txt", "r", encoding="utf-8") as f:
    SCRIPT_PROMPT_TEMPLATE = f.read()
    
# Speaking-pace estimate used to compute the word budget passed into the
# prompt above. Calibrated from real test output, not guessed: two test
# runs came in at ~3.4-3.5 words/sec including pauses (22 words -> 6.4s,
# 14 words -> 4.0s). Set slightly below that measured average as a small
# safety margin. Recalibrate this further as more real samples come in -
# it will drift a bit with speed/voice/punctuation density.
WORDS_PER_SECOND_BUDGET = 4.2

class GeminiScriptProvider:
    """Implements the ScriptProvider protocol from core/interfaces.py."""

    def __init__(self):
        self.client = genai.Client(api_key=settings.GEMINI_API_KEY)

    def generate_script(self, analysis: dict) -> dict:
        # Video duration comes from analysis["video_duration_seconds"],
        # which analysis/providers/gemini.py measures via ffprobe (exact,
        # not a guess). Convert it into a word budget for the prompt.
        video_duration = analysis.get("video_duration_seconds")
        if video_duration is None:
            raise ValueError(
                "analysis dict is missing 'video_duration_seconds' - "
                "make sure it came from the updated analysis provider."
            )
        max_words = int(video_duration * WORDS_PER_SECOND_BUDGET)
        min_words = int(max_words * 0.85)

        # Embed the analysis dict as JSON text inside the prompt string,
        # so Gemini can reason over it directly - no video re-upload needed.
        prompt = SCRIPT_PROMPT_TEMPLATE.format(
            analysis_json=json.dumps(analysis, indent=2),
            video_duration=video_duration,
            max_words=max_words,
            min_words=min_words,
        )

        response = self.client.models.generate_content(
            model=settings.GEMINI_SCRIPT_MODEL,
            contents=[prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )

        script = json.loads(response.text)

        # Prompt instructions on word count are a strong suggestion, not a
        # guarantee - the model can still miss the budget, especially on
        # longer/more complex clips. Check deterministically here so this
        # is caught immediately instead of only discovering it later by
        # listening to audio that turned out too long/short.
        actual_words = len(script.get("narration_tts", "").split())
        if actual_words > max_words:
            print(
                f"WARNING: narration_tts has {actual_words} words, over the "
                f"{max_words}-word budget for a {video_duration:.1f}s video. "
                f"Audio will likely run longer than the source clip."
            )
        elif actual_words < min_words:
            print(
                f"WARNING: narration_tts has {actual_words} words, under the "
                f"{min_words}-word target for a {video_duration:.1f}s video. "
                f"Audio may end well before the source clip does."
            )

        # "tone" is new and the model can omit it even with response_mime_type
        # set to JSON, since it's not enforcing the schema, just requesting
        # valid JSON. Fail soft here rather than crashing downstream code
        # (e.g. test_scripting.py) that expects the key to exist.
        if not script.get("tone"):
            print(
                "WARNING: script is missing 'tone' - the TTS instruct field "
                "will be blank unless you set one manually."
            )
            script["tone"] = ""

        return script