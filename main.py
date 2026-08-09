import json
import sys
import os
from pathlib import Path

from analysis.providers.gemini import GeminiAnalysisProvider
from scripting.providers.gemini import GeminiScriptProvider
from voice.providers.kokoro import KokoroVoiceProvider


def main():
    if len(sys.argv) != 2:
        print("Usage: python main.py <path_to_video>")
        sys.exit(1)

    video_path = sys.argv[1]
    clip_name = Path(video_path).stem

    os.makedirs("data/test_clips", exist_ok=True)

    analysis_provider = GeminiAnalysisProvider()
    print(f"Analyzing {video_path}...")
    analysis = analysis_provider.analyze(video_path)

    analysis_path = f"data/test_clips/{clip_name}.json"
    with open(analysis_path, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"Saved analysis to {analysis_path}")

    script_provider = GeminiScriptProvider()
    script = script_provider.generate_script(analysis)

    script_path = f"data/test_clips/{clip_name}_script.json"
    with open(script_path, "w") as f:
        json.dump(script, f, indent=2)
    print(f"Saved script to {script_path}")

    voice_provider = KokoroVoiceProvider()
    audio_path = voice_provider.synthesize(script["narration"], output_name=clip_name)
    print(f"Saved audio to {audio_path}")

    print("\n--- Script result ---")
    print(json.dumps(script, indent=2))


if __name__ == "__main__":
    main()