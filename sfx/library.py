"""
sfx/library.py

Maps a suggested_sfx description (from GeminiSFXProvider) to an actual
local audio file, using keyword matching against a curated set of SFX
categories. No API calls, no cost - just a lookup against files you
populate yourself in sfx/assets/<category>/.
"""

import random
from pathlib import Path

LIBRARY_ROOT = Path("sfx/assets")

# Each category: keywords to match against suggested_sfx text, and the
# subfolder (under LIBRARY_ROOT) containing that category's clips.
# Populate each folder with .mp3/.wav files before running SFX detection -
# this module only matches text to a folder, it doesn't generate audio.
CATEGORIES = {
    "boing_stretch": {
        "keywords": ["boing", "stretch", "spring", "bounce", "strain"],
        "folder": "boing_stretch",
    },
    "cheer_laugh": {
        "keywords": ["cheer", "laugh", "happy", "success", "yay", "cute"],
        "folder": "cheer_laugh",
    },
    "whoosh": {
        "keywords": ["whoosh", "swish", "swoosh", "transition", "cut", "zoom", "slide whistle", "falling", "descend"],
        "folder": "whoosh",
    },
    "pop": {
        "keywords": ["pop", "click", "snap", "splash", "plop", "water"],
        "folder": "pop",
    },
    "record_scratch": {
        "keywords": ["record scratch", "scratch", "stop", "freeze"],
        "folder": "record_scratch",
    },
}

DEFAULT_CATEGORY = "whoosh"  # fallback if no keywords match at all


def _score_category(text: str, keywords: list[str]) -> int:
    text_lower = text.lower()
    return sum(1 for kw in keywords if kw in text_lower)


def match_sfx_file(suggested_sfx: str) -> str:
    """
    Given a suggested_sfx description string, return the path to a
    matching local audio file. Picks the best-scoring category by
    keyword overlap (falls back to DEFAULT_CATEGORY if nothing matches),
    then picks a random file within that category's folder - so the
    same category doesn't always sound identical across a video.
    """
    best_category = None
    best_score = 0

    for name, info in CATEGORIES.items():
        score = _score_category(suggested_sfx, info["keywords"])
        if score > best_score:
            best_score = score
            best_category = name

    category = best_category or DEFAULT_CATEGORY
    folder = LIBRARY_ROOT / CATEGORIES[category]["folder"]

    candidates = list(folder.glob("*.mp3")) + list(folder.glob("*.wav"))
    if not candidates:
        raise FileNotFoundError(
            f"No SFX files found in {folder}. Populate this folder with "
            f"at least one .mp3 or .wav file for the '{category}' category."
        )

    return str(random.choice(candidates))