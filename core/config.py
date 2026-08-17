"""
Loads environment variables once, exposes them as typed attributes.
Everything else in the codebase imports `settings` from here instead
of calling os.environ directly — one source of truth for secrets/config.
"""

import os
from dotenv import load_dotenv

# Reads the .env file in the project root and populates os.environ
load_dotenv()


class Settings:
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_ANALYSIS_MODEL: str = os.getenv("GEMINI_ANALYSIS_MODEL", "gemini-3.5-flash-lite")
    GEMINI_SCRIPT_MODEL: str = os.getenv("GEMINI_SCRIPT_MODEL", "gemini-3.5-flash-lite")
    GEMINI_SFX_MODEL: str = os.getenv("GEMINI_SFX_MODEL", "gemini-3.5-flash-lite")
    
    def _check_required_keys(self):
        if not self.GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY is not set. Did you create a .env file "
                "with GEMINI_API_KEY=your_key_here?"
            )


settings = Settings()
settings._check_required_keys()