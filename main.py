"""
Main entry point for the AI_Agent project.
Run this file from Google Colab after configuring the API key.
"""

import os
import sys

PROJECT_DIR = "/content/drive/MyDrive/AI_Agent"

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from agent import ask_agent


def main():
    print("=" * 55)
    print("AI Agent - Image Analysis")
    print("Available task: count balls by color")
    print("Type 'exit' or 'quit' to stop.")
    print("=" * 55)

    while True:
        try:
            user_message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAgent stopped.")
            break

        if user_message.lower() in {"exit", "quit"}:
            print("Agent stopped.")
            break

        if not user_message:
            continue

        try:
            answer = ask_agent(user_message)
            print("\nAgent:", answer)
        except Exception as exc:
            print(f"\nError: {exc}")
            print("Check the API key, model access, installed packages, and project files.")


if __name__ == "__main__":
    main()
