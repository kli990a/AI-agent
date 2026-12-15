"""
OpenAI-powered AI Agent for the AI_Agent project.
Uses the Responses API and Function Calling.
The only implemented image-analysis tool is count_balls_by_color.
"""

import os
import sys
import json
import glob
from openai import OpenAI

PROJECT_DIR = "/content/drive/MyDrive/AI_Agent"
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from config import OPENAI_MODEL
from tools import count_balls_by_color

IMAGES_DIR = os.path.join(PROJECT_DIR, "images")


def _get_api_key():
    """Read the API key from Colab Secrets or an environment variable."""
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        try:
            from google.colab import userdata
            key = userdata.get("OPENAI_API_KEY")
        except Exception:
            key = None
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Add it in Colab Secrets "
            "using the exact name OPENAI_API_KEY."
        )
    return key


client = OpenAI(api_key=_get_api_key())

AVAILABLE_TOOLS = [
    {
        "type": "function",
        "name": "count_balls_by_color",
        "description": (
            "Count balls of a requested color in image files located "
            "directly inside the project's images folder. This is the "
            "only image-analysis function currently implemented."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "color": {
                    "type": "string",
                    "description": (
                        "Requested ball color, such as blue, red, green, "
                        "yellow, orange, pink, purple, white, black, gray, or brown."
                    )
                }
            },
            "required": ["color"],
            "additionalProperties": False
        },
        "strict": True
    }
]

INSTRUCTIONS = """
You are the conversational AI agent for an image-analysis project.

The only implemented image tool is count_balls_by_color. Use it when
the user asks to count balls of a color in the images folder.

Do not claim to detect cars, people, faces, emotions, text, or any other
category. Those functions are not implemented. If asked for an unavailable
task, clearly say that the function is not currently available.

Never invent results. Counts are model estimates. Reply in the language
used by the user.
"""


def _get_image_paths():
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    paths = []
    for pattern in extensions:
        paths.extend(glob.glob(os.path.join(IMAGES_DIR, pattern)))
    return sorted(set(paths))


def _run_tool(name, arguments):
    if name != "count_balls_by_color":
        return {"error": f"The function '{name}' is not available."}

    color = str(arguments.get("color", "")).strip()
    if not color:
        return {"error": "Please specify a ball color."}

    image_paths = _get_image_paths()
    if not image_paths:
        return {
            "error": (
                "No supported images found. Upload images into: "
                + IMAGES_DIR
            )
        }

    return count_balls_by_color(image_paths=image_paths, color=color)


def ask_agent(user_message, max_tool_rounds=3):
    """Send a message to OpenAI and execute only registered function calls."""
    if not isinstance(user_message, str) or not user_message.strip():
        return "Please enter a message."

    response = client.responses.create(
        model=OPENAI_MODEL,
        instructions=INSTRUCTIONS,
        tools=AVAILABLE_TOOLS,
        input=user_message
    )

    for _ in range(max_tool_rounds):
        calls = [
            item for item in response.output
            if getattr(item, "type", None) == "function_call"
        ]

        if not calls:
            return response.output_text or "I couldn't produce a text response."

        outputs = []
        for call in calls:
            try:
                arguments = json.loads(call.arguments)
                result = _run_tool(call.name, arguments)
            except Exception as exc:
                result = {"error": str(exc)}

            outputs.append({
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": json.dumps(result, ensure_ascii=False)
            })

        response = client.responses.create(
            model=OPENAI_MODEL,
            instructions=INSTRUCTIONS,
            tools=AVAILABLE_TOOLS,
            previous_response_id=response.id,
            input=outputs
        )

    return "The request exceeded the tool-call limit. Please try again."


if __name__ == "__main__":
    print("Import ask_agent from main.py to start the agent.")
