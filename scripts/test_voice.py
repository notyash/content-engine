import json
import sys
from pathlib import Path

from voice.providers.kokoro import KokoroVoiceProvider


def main():
    if len(sys.argv) != 2:
        print("Usage: python scripts/test_voice.py <script.json>")
        sys.exit(1)

    script_path = sys.argv[1]
    clip_name = Path(script_path).stem.removesuffix("_script")

    with open(script_path) as f:
        script = json.load(f)

    voice_provider = KokoroVoiceProvider()
    print(f"Synthesizing narration for {script_path}...")

    expected_audio_path = f"data/test_clips/{clip_name}.wav"
    if Path(expected_audio_path).exists():
        print(f"Note: overwriting existing {expected_audio_path}")
        
    audio_path = voice_provider.synthesize(script["narration"], output_name=clip_name)

    print(f"Saved audio to {audio_path}")


if __name__ == "__main__":
    main()