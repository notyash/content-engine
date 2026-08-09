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
    clip_name = Path(analysis_path).stem

    with open(analysis_path) as f:
        analysis = json.load(f)

    script_provider = GeminiScriptProvider()
    print(f"Creating script for {analysis_path}...")

    script = script_provider.generate_script(analysis)

    os.makedirs("data/test_clips", exist_ok=True)
    
    script_path = f"data/test_clips/{clip_name}_script.json"
    
    if Path(script_path).exists():
        print(f"Note: overwriting existing {script_path}")
        
    with open(script_path, "w") as f:
        json.dump(script, f, indent=2)
    print(f"Saved script to {script_path}")


if __name__ == "__main__":
    main()