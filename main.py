"""Maki: a local, hands-free anime companion in your browser.

Run:  uv run main.py                 (uses asr / tts from character_config.yaml)
      uv run main.py --no-browser    (start app only; useful for start_maki.bat)
"""
import argparse
import time

from riko import asr, llm, tts, viewer
from riko.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Maki.")
    parser.add_argument("--asr", choices=["local", "groq"], help="speech to text (overrides the config)")
    parser.add_argument("--tts", choices=["sovits", "fish"], help="her voice (overrides the config)")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = parser.parse_args()

    cfg = load_config()
    cfg["asr"] = args.asr or cfg["asr"]
    cfg["tts"] = args.tts or cfg["tts"]

    print(f"\n=== Maki  |  model: {cfg['model']}  |  ears: {cfg['asr']}  |  voice: {cfg['tts']} ===", flush=True)
    llm.check(cfg)
    asr.check(cfg)
    tts.check(cfg)
    viewer.start(cfg, open_browser=not args.no_browser)
    llm.warmup(cfg)
    print("[maki] ready - open http://127.0.0.1:8080 if the browser did not open", flush=True)
    try:
        while True:
            time.sleep(1)
    except (KeyboardInterrupt, EOFError):
        print("\nBye!", flush=True)


if __name__ == "__main__":
    main()
