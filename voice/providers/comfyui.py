"""
voice/providers/comfyui.py
Connects to a running ComfyUI instance to generate audio via Qwen-TTS,
downloading the resulting audio asset directly from ComfyUI's server API.
"""

import json
import os
import time
import urllib.request

# ==========================================
# CONFIGURATION
# ==========================================
COMFY_URL = "http://127.0.0.1:8188"
WORKFLOW_JSON_PATH = "voice/qwen_workflow_api.json"

QWEN_NODE_ID = "7"  # FB_Qwen3TTSVoiceClone node
SAVE_NODE_ID = "9"  # PreviewAudio / Save node (or whatever node outputs the audio asset)
# ==========================================


class ComfyUIVoiceProvider:
    """Implements the VoiceProvider protocol by querying ComfyUI and downloading the asset."""

    def synthesize(self, script_text: str, output_name: str = "narration") -> str:
        # 1. Load workflow JSON
        with open(WORKFLOW_JSON_PATH, "r", encoding="utf-8") as f:
            workflow = json.load(f)

        # 2. Inject target script text
        workflow[QWEN_NODE_ID]["inputs"]["target_text"] = script_text

        # 3. Send prompt to ComfyUI
        data = json.dumps({"prompt": workflow}).encode("utf-8")
        req = urllib.request.Request(
            f"{COMFY_URL}/prompt",
            data=data,
            headers={"Content-Type": "application/json"},
        )

        print("Sending audio generation job to ComfyUI...")
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read())
            prompt_id = result["prompt_id"]

        # 4. Poll history until job finishes and asset metadata is available
        print(f"Waiting for ComfyUI to finish (Prompt ID: {prompt_id})...")
        audio_info = None
        while True:
            history_req = urllib.request.Request(f"{COMFY_URL}/history/{prompt_id}")
            with urllib.request.urlopen(history_req) as history_res:
                history = json.loads(history_res.read())

                if prompt_id in history:
                    outputs = history[prompt_id]["outputs"]
                    if SAVE_NODE_ID in outputs and "audio" in outputs[SAVE_NODE_ID]:
                        audio_info = outputs[SAVE_NODE_ID]["audio"][0]
                        break
            time.sleep(2)

        # 5. Extract asset file details provided by ComfyUI
        filename = audio_info["filename"]
        subfolder = audio_info.get("subfolder", "")
        folder_type = audio_info.get("type", "output")

        # Determine file extension (defaulting to .flac)
        ext = os.path.splitext(filename)[1] or ".flac"
        final_destination = f"{output_name}{ext}"

        # Ensure target folder exists
        os.makedirs(os.path.dirname(final_destination), exist_ok=True)

        # 6. Download the audio asset from ComfyUI's /view API endpoint
        query_params = urllib.parse.urlencode({
            "filename": filename,
            "subfolder": subfolder,
            "type": folder_type
        })
        view_url = f"{COMFY_URL}/view?{query_params}"

        print(f"Downloading audio asset from ComfyUI server: {filename}...")
        with urllib.request.urlopen(view_url) as resp, open(final_destination, "wb") as out_file:
            out_file.write(resp.read())

        print(f"Successfully saved audio to {final_destination}")
        return final_destination