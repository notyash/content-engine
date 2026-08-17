"""
captions/providers/whisperx.py

Implements CaptionProvider using WhisperX's forced alignment (wav2vec2).
We already know the exact narration text - it's the script we generated
ourselves - so this skips Whisper's transcription step entirely and only
runs alignment: given known text + audio, find exactly when each word
is spoken. Faster than full transcription and can't mishear words,
since there's nothing to transcribe.
"""

import whisperx

DEVICE = "cpu"       # avoids WSL/CUDA setup friction; fast enough for short clips
LANGUAGE = "en"


class WhisperXCaptionProvider:
    """Implements the CaptionProvider protocol from core/interfaces.py."""

    def __init__(self):
        # Loaded once in __init__, reused across calls - same reasoning
        # as KokoroVoiceProvider loading its model once, not per-call.
        self.align_model, self.align_metadata = whisperx.load_align_model(
            language_code=LANGUAGE, device=DEVICE
        )

    def generate_captions(self, script_text: str, audio_path: str) -> list[dict]:
        audio = whisperx.load_audio(audio_path)
        duration_seconds = len(audio) / 16000  # WhisperX loads audio at 16kHz

        # We're not transcribing, so we hand WhisperX one segment covering
        # the whole clip, containing the text we already know was spoken.
        segments = [{"text": script_text, "start": 0.0, "end": duration_seconds}]

        result = whisperx.align(
            segments, self.align_model, self.align_metadata, audio, DEVICE
        )

        words = []
        for segment in result["segments"]:
            for word_info in segment.get("words", []):
                words.append({
                    "word": word_info.get("word"),
                    "start": word_info.get("start"),
                    "end": word_info.get("end"),
                })

        return words