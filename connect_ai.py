"""Connects ClaimArena to an AI model:  python connect_ai.py"""
from getpass import getpass

from claimarena.llm import ENV_FILE

FIREWORKS = "https://api.fireworks.ai/inference/v1"
MODEL = "accounts/fireworks/routers/deepseek-v4p1-flash-1214-us"


def main() -> None:
    print("Paste your key and press Enter. Nothing will appear while you paste, and that is normal.")
    key = getpass("API key: ").strip().strip("\"'")
    if not key:
        raise SystemExit("No key was entered, so nothing was saved.")
    url = input("Service address (press Enter for Fireworks): ").strip() or FIREWORKS
    model = input(f"Model name (press Enter for {MODEL.split('/')[-1]}): ").strip() or MODEL
    ENV_FILE.write_text(f"CLAIMARENA_API_KEY={key}\nCLAIMARENA_BASE_URL={url}\nCLAIMARENA_MODEL={model}\n", encoding="utf-8")
    print("Saved in a private .env file. Do not share that file. Now run:  python run_team.py")


if __name__ == "__main__":
    main()
