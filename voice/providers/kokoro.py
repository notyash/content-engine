"""
voice/providers/kokoro.py

Implements VoiceProvider using Kokoro, a small (82M param) open-weight
TTS model that runs locally - no API key, no per-character cost, no
account. Runs on CPU by default; fast enough that GPU isn't needed yet.
"""

import re
from pathlib import Path
import numpy as np
import soundfile as sf
from kokoro import KPipeline

DEFAULT_VOICE = "af_heart"   # Pinned - do not let the script provider choose this
DEFAULT_LANG_CODE = "a"      # "a" = American English
SAMPLE_RATE = 24000          # Kokoro always outputs 24kHz audio

# Pause length depends on WHAT ended the chunk, not just that a chunk
# ended. A flat pause after every boundary is what was producing the
# uniform ~250-340ms gaps we measured earlier - it reads as mechanical
# because real speech doesn't pause the same length after a comma as
# after a full sentence.
PAUSE_ELLIPSIS_MS = 380   # "..." - deliberate dramatic beat
PAUSE_SENTENCE_MS = 240   # . ! ?  - end of a thought
PAUSE_COMMA_MS = 110      # , ; :  - small breath, not a stop
PAUSE_DEFAULT_MS = 50     # chunk broke with no strong punctuation (rare) - keep it tight

# Fade applied at chunk boundaries so we don't concatenate audio directly
# against silence (or another chunk) at a nonzero sample, which is what
# causes audible clicks/pops.
CROSSFADE_MS = 15


class KokoroVoiceProvider:
    """Implements the VoiceProvider protocol from core/interfaces.py."""

    def __init__(self, lang_code: str = DEFAULT_LANG_CODE):
        # Loads the model into memory once, reused across calls.
        self.pipeline = KPipeline(lang_code=lang_code)

    def _pause_duration_ms(self, chunk_text: str) -> int:
        """Decide how long to pause after this chunk based on the
        punctuation it ends with, instead of a single fixed value."""
        stripped = chunk_text.strip()
        if not stripped:
            return PAUSE_DEFAULT_MS
        if stripped.endswith("...") or stripped.endswith("…"):
            return PAUSE_ELLIPSIS_MS
        if stripped[-1] in ".!?":
            return PAUSE_SENTENCE_MS
        if stripped[-1] in ",;:":
            return PAUSE_COMMA_MS
        return PAUSE_DEFAULT_MS

    def _fade(self, audio: np.ndarray, sr: int, fade_ms: int = CROSSFADE_MS) -> np.ndarray:
        """Apply a short linear fade-in and fade-out to an audio chunk so
        it doesn't click when butted up against silence or another chunk."""
        n = int(sr * (fade_ms / 1000.0))
        if n <= 0 or len(audio) < 2 * n:
            return audio
        audio = audio.copy()
        fade_in = np.linspace(0.0, 1.0, n, dtype=np.float32)
        fade_out = np.linspace(1.0, 0.0, n, dtype=np.float32)
        audio[:n] *= fade_in
        audio[-n:] *= fade_out
        return audio

    def synthesize(
        self,
        script_text: str,
        output_name: str = "narration",
        voice: str | None = None,
        speed: float = 0.98,
    ) -> str:
        # Voice is intentionally fixed to DEFAULT_VOICE unless explicitly
        # overridden here in code - the script provider no longer supplies
        # this, so Gemini can't drift the voice choice per-clip.
        target_voice = voice if voice is not None else DEFAULT_VOICE

        # Clean extra whitespace while keeping ellipses and punctuation intact
        cleaned_text = re.sub(r'\s+', ' ', script_text).strip()
        audio_chunks = []

        # Generate audio chunks from Kokoro. The generator yields one
        # (graphemes, phonemes, audio) tuple per chunk - we use the
        # graphemes (the actual text of that chunk) to decide the pause
        # that follows it.
        generator = self.pipeline(cleaned_text, voice=target_voice, speed=speed)

        # Kokoro yields audio as a torch.Tensor, not a numpy array - convert
        # here so every downstream op (fade, concatenate, sf.write) is
        # working with plain numpy and doesn't need to know about torch.
        chunks = [
            (gs, audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio))
            for gs, _, audio in generator
            if len(audio) > 0
        ]

        if not chunks:
            raise ValueError("No audio was generated from the provided script text.")

        for i, (chunk_text, audio) in enumerate(chunks):
            audio_chunks.append(self._fade(audio, SAMPLE_RATE))

            # No trailing silence after the very last chunk.
            if i < len(chunks) - 1:
                pause_ms = self._pause_duration_ms(chunk_text)
                silence_samples = int(SAMPLE_RATE * (pause_ms / 1000.0))
                audio_chunks.append(np.zeros(silence_samples, dtype=np.float32))

        # Stitch all audio and silence chunks into one continuous array
        full_audio = np.concatenate(audio_chunks)

        # Ensure output directory exists before writing
        output_dir = Path("data/input")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{output_name}.wav"

        sf.write(str(output_path), full_audio, SAMPLE_RATE)

        return str(output_path)