import json
import os
import sys
from pathlib import Path

from captions.providers.whisperx import WhisperXCaptionProvider


def main():
    if len(sys.argv) != 2:
        print("Usage: python test_captions.py <path_to_script.json>")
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

    # ComfyUIVoiceProvider.synthesize() names the file `{output_name}{ext}`,
    # where ext comes from whatever ComfyUI's save node actually produced
    # (defaults to .flac, but isn't guaranteed). Since test_voice.py used
    # f"{output_dir}/{clip_name}" as output_name, the audio file is
    # <clip_name>.<something> in output_dir — glob for it instead of
    # hardcoding an extension.
    candidates = [
        p for p in Path(output_dir).glob(f"{clip_name}.*")
        if p.suffix not in (".txt", ".json")
    ]

    if not candidates:
        print(f"Error: Could not find an audio file for {clip_name} in {output_dir}")
        print("Did you run test_voice.py first?")
        sys.exit(1)

    if len(candidates) > 1:
        print(f"Warning: multiple candidate audio files found, using the first: {candidates}")

    audio_path = str(candidates[0])

    caption_provider = WhisperXCaptionProvider()
    print(f"Generating captions for {clip_name} via WhisperX (audio: {audio_path})...")

    captions = caption_provider.generate_captions(
        script_text=narration_text,
        audio_path=audio_path,
    )

    captions_path = f"{output_dir}/{clip_name}_captions.json"
    with open(captions_path, "w", encoding="utf-8") as f:
        json.dump(captions, f, indent=2)

    print(f"Saved captions to {captions_path}")


if __name__ == "__main__":
    main()