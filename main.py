import json
import os
import sys
from pathlib import Path

from analysis.providers.gemini import GeminiAnalysisProvider
from scripting.providers.gemini import GeminiScriptProvider
from voice.providers.comfyui import ComfyUIVoiceProvider
from captions.providers.whisperx import WhisperXCaptionProvider
from sfx.providers.gemini import GeminiSFXProvider
from sfx.library import match_sfx_file


def main():
    if len(sys.argv) != 2:
        print("Usage: python main.py <path_to_video>")
        sys.exit(1)

    video_path = sys.argv[1]
    clip_name = Path(video_path).stem

    # Create dedicated output directory: data/output/<clip_name>/
    output_dir = f"data/output/{clip_name}"
    os.makedirs(output_dir, exist_ok=True)

    # 1. Video Analysis
    analysis_provider = GeminiAnalysisProvider()
    print(f"Analyzing {video_path}...")
    analysis = analysis_provider.analyze(video_path)

    analysis_path = f"{output_dir}/{clip_name}_analysis.json"
    with open(analysis_path, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)
    print(f"Saved analysis to {analysis_path}")

    # 2. Script Generation
    script_provider = GeminiScriptProvider()
    script = script_provider.generate_script(analysis)

    script_path = f"{output_dir}/{clip_name}_script.json"
    with open(script_path, "w", encoding="utf-8") as f:
        json.dump(script, f, indent=2)
    print(f"Saved script to {script_path}")

    # 3. Export ComfyUI-ready Text Artifacts
    narration_txt_path = f"{output_dir}/{clip_name}_narration.txt"
    with open(narration_txt_path, "w", encoding="utf-8") as f:
        f.write(script.get("narration_tts", ""))
    print(f"Saved narration text to {narration_txt_path}")

    instruct_txt_path = f"{output_dir}/{clip_name}_instruct.txt"
    with open(instruct_txt_path, "w", encoding="utf-8") as f:
        f.write(script.get("tone", ""))
    print(f"Saved instruct text to {instruct_txt_path}")

    # 4. Voice Synthesis via ComfyUI (Read straight from the .txt file to preserve newlines)
    with open(narration_txt_path, "r", encoding="utf-8") as f:
        narration_text = f.read()

    voice_provider = ComfyUIVoiceProvider()
    audio_output_prefix = f"{output_dir}/{clip_name}"

    audio_path = voice_provider.synthesize(
        script_text=narration_text,
        output_name=audio_output_prefix,
    )
    print(f"Saved audio to {audio_path}")

    # 5. Caption Generation via WhisperX (forced alignment against known narration text)
    caption_provider = WhisperXCaptionProvider()
    print(f"Generating captions for {clip_name} via WhisperX...")

    captions = caption_provider.generate_captions(
        script_text=narration_text,
        audio_path=audio_path,
    )

    captions_path = f"{output_dir}/{clip_name}_captions.json"
    with open(captions_path, "w", encoding="utf-8") as f:
        json.dump(captions, f, indent=2)
    print(f"Saved captions to {captions_path}")

    # 6. SFX Detection via Gemini (visual events on the source video,
    # not caption/word timings - see sfx/providers/gemini.py)
    sfx_provider = GeminiSFXProvider()
    print(f"Detecting SFX moments for {video_path} via Gemini...")

    sfx_data = sfx_provider.detect_sfx_moments(video_path)

    for moment in sfx_data.get("sfx_moments", []):
        moment["matched_file"] = match_sfx_file(moment["suggested_sfx"])

    sfx_path = f"{output_dir}/{clip_name}_sfx.json"
    with open(sfx_path, "w", encoding="utf-8") as f:
        json.dump(sfx_data, f, indent=2)
    print(f"Saved SFX data to {sfx_path}")

    print(f"Pipeline complete! Final SFX data saved to {sfx_path}")


if __name__ == "__main__":
    main()