"""
CaptionProvider implementation using WhisperX for forced alignment.
Since we already know the exact narration text (from script generation),
we skip ASR transcription entirely and go straight to alignment —
faster and avoids ASR hallucination/mistranscription risk.
"""

import whisperx
import torch


class WhisperXCaptionProvider:
    """Generates word-level caption timings by aligning known narration
    text against its synthesized audio using WhisperX's forced aligner."""

    def __init__(self, device: str | None = None, language: str = "en"):
        # Auto-detect GPU if available, fall back to CPU
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.language = language

        # Load the alignment model once at init (not per-call) — it's
        # relatively expensive to load and provider instances are
        # expected to live for the pipeline's duration.
        self.align_model, self.align_metadata = whisperx.load_align_model(
            language_code=self.language,
            device=self.device,
        )

    def generate_captions(self, script_text: str, audio_path: str) -> dict:
        audio = whisperx.load_audio(audio_path)

        # WhisperX alignment expects a list of coarse "segments" with
        # text + approximate start/end. We hand it one segment spanning
        # the whole clip since we're skipping ASR — the CTC aligner
        # does the real word-level work regardless of how coarse this is.
        duration = len(audio) / whisperx.audio.SAMPLE_RATE
        segments = [{"text": script_text, "start": 0.0, "end": duration}]

        result = whisperx.align(
            segments,
            self.align_model,
            self.align_metadata,
            audio,
            self.device,
            return_char_alignments=False,
        )

        # result["segments"] contains word-level timing under each
        # segment's "words" key — flatten into our schema.
        words = []
        for segment in result["segments"]:
            for w in segment.get("words", []):
                words.append({
                    "word": w["word"],
                    "start": w.get("start"),
                    "end": w.get("end"),
                })

        return {"words": words}