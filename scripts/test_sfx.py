import json
import os
import sys
from pathlib import Path

from sfx.providers.gemini import GeminiSFXProvider
from sfx.library import match_sfx_file


def main():
    if len(sys.argv) != 2:
        print("Usage: python test_sfx.py <path_to_video>")
        sys.exit(1)

    video_path = sys.argv[1]
    clip_name = Path(video_path).stem

    output_dir = f"data/output/{clip_name}"
    os.makedirs(output_dir, exist_ok=True)

    sfx_provider = GeminiSFXProvider()
    print(f"Detecting SFX moments for {video_path} via Gemini...")

    sfx_data = sfx_provider.detect_sfx_moments(video_path)

    # Attach a matched local audio file to each detected moment
    for moment in sfx_data.get("sfx_moments", []):
        moment["matched_file"] = match_sfx_file(moment["suggested_sfx"])

    sfx_path = f"{output_dir}/{clip_name}_sfx.json"
    with open(sfx_path, "w", encoding="utf-8") as f:
        json.dump(sfx_data, f, indent=2)

    print(f"Saved SFX data to {sfx_path}")


if __name__ == "__main__":
    main()