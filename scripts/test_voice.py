import json
import os
import sys
from pathlib import Path

from voice.providers.comfyui import ComfyUIVoiceProvider


def main():
    if len(sys.argv) != 2:
        print("Usage: python test_voice.py <path_to_script.json>")
        sys.exit(1)

    script_path = sys.argv[1]
    clip_name = Path(script_path).stem.removesuffix("_script")

    # Ensures folder exists: data/output/<name_of_the_video_inputted>/
    output_dir = f"data/output/{clip_name}"
    os.makedirs(output_dir, exist_ok=True)

    # Read narration text directly from the saved .txt file to preserve newlines
    narration_txt_path = f"{output_dir}/{clip_name}_narration.txt"
    if not Path(narration_txt_path).exists():
        print(f"Error: Could not find narration file at {narration_txt_path}")
        sys.exit(1)

    with open(narration_txt_path, "r", encoding="utf-8") as f:
        narration_text = f.read()

    voice_provider = ComfyUIVoiceProvider()
    print(f"Synthesizing narration for {clip_name} via ComfyUI...")

    audio_output_prefix = f"{output_dir}/{clip_name}"

    audio_path = voice_provider.synthesize(
        script_text=narration_text,
        output_name=audio_output_prefix,
    )

    print(f"Saved audio to {audio_path}")


if __name__ == "__main__":
    main()