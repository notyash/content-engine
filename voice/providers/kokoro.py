"""
voice/providers/kokoro.py

Implements VoiceProvider using Kokoro, a small (82M param) open-weight
TTS model that runs locally - no API key, no per-character cost, no
account. Runs on CPU by default; fast enough that GPU isn't needed yet.
"""

from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro import KPipeline

VOICE = "af_heart"   # American English, warm female voice - one of Kokoro's built-in voices
LANG_CODE = "a"       # "a" = American English, must match the voice's language
SAMPLE_RATE = 24000   # Kokoro always outputs 24kHz audio


class KokoroVoiceProvider:
    """Implements the VoiceProvider protocol from core/interfaces.py."""

    def __init__(self):
        # Loads the model into memory once, reused across calls -
        # creating a new KPipeline per call would reload the model every time.
        self.pipeline = KPipeline(lang_code=LANG_CODE)

    def synthesize(self, script_text: str, output_name: str = "narration") -> str:
        # Kokoro internally splits long text into sentence-level chunks and
        # yields one (graphemes, phonemes, audio) tuple per chunk - we only
        # need the audio piece, so the other two are discarded with `_`.
        audio_chunks = []
        generator = self.pipeline(script_text, voice=VOICE)
        for _, _, audio in generator:
            audio_chunks.append(audio)

        # Stitch all sentence-level audio chunks into one continuous track
        full_audio = np.concatenate(audio_chunks)

        output_path = f"data/test_clips/{output_name}.wav"
        sf.write(output_path, full_audio, SAMPLE_RATE)

        return output_path