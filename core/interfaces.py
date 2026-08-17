"""
Defines the contract each AI provider must follow. pipeline.py (and
anything else orchestrating stages) depends only on these interfaces,
never on a concrete provider like Gemini directly. That's what makes
swapping Gemini -> GPT-4o -> a local model a config change instead of
a rewrite.

Python's `Protocol` is structural typing (like a Rust trait, or an
interface in Go): any class with a matching method signature satisfies
the protocol, no explicit inheritance needed.
"""

from typing import Protocol


class AnalysisProvider(Protocol):
    """
    Takes a path to a video file, returns structured metadata describing
    what's in it: objects, actions, setting, tone, story structure, etc.
    """

    def analyze(self, video_path: str) -> dict:
        ...


class ScriptProvider(Protocol):
    """
    Takes the analysis dict produced by an AnalysisProvider, returns a
    dict describing the generated script: hook, narration, structure.
    """

    def generate_script(self, analysis: dict) -> dict:
        ...


class VoiceProvider(Protocol):
    """Defines the contract for TTS voice providers."""

    def synthesize(
        self,
        script_text: str,
        output_name: str = "narration",
    ) -> str:
        ...


class CaptionProvider(Protocol):
    """
    Takes the narration text and the path to its matching audio file,
    returns a dict containing word-level timing data:
    {"words": [{"word": ..., "start": ..., "end": ...}, ...]}
    """

    def generate_captions(self, script_text: str, audio_path: str) -> dict:
        ...


class SFXProvider(Protocol):
    """
    Takes the path to a video file (currently the raw source video;
    once multi-clip editing exists, this will be the reorganized/edited
    output instead), returns a dict describing detected SFX trigger
    moments:
    {"sfx_moments": [
        {"timestamp": ..., "description": ..., "suggested_sfx": ...},
        ...
    ]}
    """

    def detect_sfx_moments(self, video_path: str) -> dict:
        ...