import json
import os
import sys
from pathlib import Path

from analysis.providers.gemini import GeminiAnalysisProvider


def main():
    if len(sys.argv) != 2:
        print("Usage: python -m scripts.test_analysis <path_to_video>")
        sys.exit(1)

    video_path = sys.argv[1]
    clip_name = Path(video_path).stem

    analysis_provider = GeminiAnalysisProvider()
    print(f"Analyzing {video_path}...")
    analysis = analysis_provider.analyze(video_path)

    os.makedirs("data/test_clips", exist_ok=True)
    analysis_path = f"data/test_clips/{clip_name}.json"

    if Path(analysis_path).exists():
        print(f"Note: overwriting existing {analysis_path}")

    with open(analysis_path, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"Saved analysis to {analysis_path}")


if __name__ == "__main__":
    main()