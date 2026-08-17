import json
import sys
import os
from pathlib import Path

from scripting.providers.gemini import GeminiScriptProvider


def main():
    if len(sys.argv) != 2:
        print("Usage: python test_scripting.py <analysis.json>")
        sys.exit(1)

    analysis_path = sys.argv[1]
    clip_name = Path(analysis_path).stem.replace("_analysis", "")

    with open(analysis_path) as f:
        analysis = json.load(f)

    script_provider = GeminiScriptProvider()
    print(f"Creating script for {analysis_path}...")

    script = script_provider.generate_script(analysis)

    os.makedirs("data/input", exist_ok=True)

    script_path = f"data/input/{clip_name}_script.json"

    if Path(script_path).exists():
        print(f"Note: overwriting existing {script_path}")

    with open(script_path, "w") as f:
        json.dump(script, f, indent=2)
    print(f"Saved script to {script_path}")

    # json.dump escapes real newlines in narration_tts as literal "\n"
    # (two characters) inside the .json file - copying text straight out
    # of that file would paste literal backslash-n into ComfyUI instead
    # of an actual line break. Writing narration_tts to its own .txt file
    # here uses the already-decoded Python string, so it contains real
    # newline characters - safe to copy-paste directly into target_text.
    narration_txt_path = f"data/input/{clip_name}_narration.txt"
    with open(narration_txt_path, "w") as f:
        f.write(script.get("narration_tts", ""))
    print(f"Saved narration text (ComfyUI-ready) to {narration_txt_path}")

    # Same idea for "tone" - it's a short delivery descriptor meant to be
    # pasted straight into the Voice Clone node's "instruct" box, so give
    # it its own plain-text file rather than making you copy it out of
    # the JSON (and strip quotes/commas) by hand.
    instruct_txt_path = f"data/input/{clip_name}_instruct.txt"
    with open(instruct_txt_path, "w") as f:
        f.write(script.get("tone", ""))
    print(f"Saved instruct text (ComfyUI-ready) to {instruct_txt_path}")


if __name__ == "__main__":
    main()