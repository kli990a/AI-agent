"""
Configuration for the OpenAI API version of AI_Agent.
The API key is stored in Google Colab Secrets, not in this file.
"""

import os

PROJECT_DIR = "/content/drive/MyDrive/AI_Agent"
IMAGES_DIR = os.path.join(PROJECT_DIR, "images")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")
MODELS_DIR = os.path.join(PROJECT_DIR, "models")

# GPT-6 Luna: cost-efficient model with function-calling support.
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")


def validate_config():
    missing = [
        folder for folder in (PROJECT_DIR, IMAGES_DIR, OUTPUT_DIR)
        if not os.path.isdir(folder)
    ]
    if missing:
        raise FileNotFoundError(
            "Required project folders not found: " + ", ".join(missing)
        )
    return True
