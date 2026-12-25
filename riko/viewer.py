"""Her body: a tiny web server for the avatar page (client/index.html).

The browser app calls these endpoints while it talks to her hands-free:
  POST /api/transcribe  raw WAV bytes -> {"text": ...}
  POST /api/reply       {"text": ...} -> {"reply", "emotion", "sentences"}
  POST /api/tts         {"text": ...} -> audio/wav bytes
  GET  /api/health      {"ok": true}
  GET  /                the app
  GET  /maki.vrm        her avatar model
"""
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from riko import asr, llm, tts
from riko.config import ROOT

HOST, PORT = "127.0.0.1", 8080
CHROME_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

_avatar = None
_avatar_enabled = False
_config = None
_reply_lock = threading.Lock()
_tts_lock = threading.Lock()


def _normalize_lang(value):
    return "ja" if str(value or "").strip().lower().startswith("ja") else "en"


class _Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            return self._send_json({"ok": True, "avatar": _avatar_enabled})
        if _avatar and path == f"/{_avatar.name}":
            return self._send_bytes(_avatar.read_bytes(), "application/octet-stream")
        if path == "/maki.ico":
            icon = ROOT / "assets" / "maki.ico"
            if icon.is_file():
                return self._send_bytes(icon.read_bytes(), "image/x-icon")
        if path in ("/", "/index.html"):
            return self._send_bytes((ROOT / "client" / "index.html").read_bytes(),
                                    "text/html; charset=utf-8", no_store=True)
        if path.startswith("/api/"):
            return self._send_json({"error": "not found"}, status=404)
        return super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/transcribe":
                return self._handle_transcribe()
            if path == "/api/reply":
                return self._handle_reply()
            if path == "/api/tts":
                return self._handle_tts()
            if path == "/api/stop":
                return self._send_json({"ok": True})
            if path == "/done":
                return self._send_json({})
            return self._send_json({"error": "not found"}, status=404)
        except Exception as e:
            print(f"[server] {path} failed: {type(e).__name__}: {e}", flush=True)
            return self._send_json({"error": str(e)}, status=500)

    def _handle_transcribe(self):
        body = self._read_body()
        if not body:
            return self._send_json({"text": ""})
        query = parse_qs(urlparse(self.path).query)
        lang = _normalize_lang((query.get("lang") or ["en"])[0])
        text = asr.transcribe_audio(body, _config, language=lang)
        print(f"You:  {text}" if text else "[asr] heard nothing", flush=True)
        return self._send_json({"text": text})

    def _handle_reply(self):
        payload = json.loads(self._read_body().decode("utf-8") or "{}")
        text = str(payload.get("text") or "").strip()
        lang = _normalize_lang(payload.get("lang"))
        if not text:
            return self._send_json({"error": "empty text"}, status=400)
        with _reply_lock:
            t0 = time.perf_counter()
            result = llm.reply_turn(text, _config, lang=lang)
            elapsed = time.perf_counter() - t0
        parts = tts.sentences(result["text"], lang=lang)
        print(f"You:  {text}", flush=True)
        print(f"Maki: {result['text']}  [{result['emotion']}]", flush=True)
        print(f"[timing] llm: {elapsed:.2f}s", flush=True)
        return self._send_json({
            "reply": result["text"],
            "emotion": result["emotion"],
            "sentences": parts,
        })

    def _handle_tts(self):
        payload = json.loads(self._read_body().decode("utf-8") or "{}")
        text = str(payload.get("text") or "").strip()
        lang = _normalize_lang(payload.get("lang"))
        if not text:
            return self._send_json({"error": "empty text"}, status=400)
        try:
            speed = max(0.6, min(1.6, float(payload.get("speed", 1.0))))
        except (TypeError, ValueError):
            speed = 1.0
        with _tts_lock:
            t0 = time.perf_counter()
            audio = tts.synthesize(text, _config, speed=speed, lang=lang)
            elapsed = time.perf_counter() - t0
        print(f"[timing] tts: {elapsed:.2f}s", flush=True)
        return self._send_bytes(audio, "audio/wav")

    def _read_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def _send_json(self, obj, status=200):
        self._send_bytes(json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                         "application/json; charset=utf-8", status=status)

    def _send_bytes(self, body, content_type, status=200, no_store=False):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if no_store:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


def _open_page(url):
    candidates = []
    env_browser = (os.getenv("RIKO_BROWSER") or "").strip().strip('"')
    if env_browser:
        candidates.append(env_browser)
    candidates.append(str(CHROME_PATH))
    for candidate in candidates:
        path = Path(candidate)
        if path.is_file():
            try:
                subprocess.Popen([str(path), url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            except OSError as e:
                print(f"[viewer] could not launch {path}: {e}", flush=True)
        else:
            print(f"[viewer] browser not found: {path}", flush=True)
    try:
        if os.name == "nt":
            os.startfile(url)
        else:
            webbrowser.open(url)
    except Exception as e:
        print(f"[viewer] could not open a browser ({e}). Open {url} yourself.", flush=True)


def start(cfg, open_browser=True):
    global _avatar, _avatar_enabled, _config
    _config = cfg
    avatar_cfg = cfg.get("avatar") or {}
    if not avatar_cfg.get("enabled", True):
        _avatar_enabled = False
        print("[viewer] avatar is off; her voice will play on your speakers", flush=True)
        return
    _avatar_enabled = True
    avatar_path = avatar_cfg.get("path", "assets/avatar/maki.vrm")
    _avatar = ROOT / avatar_path
    if not _avatar.exists():
        sys.exit(f"[setup] Avatar not found: {_avatar}. Check avatar.path in character_config.yaml.")
    try:
        server = ThreadingHTTPServer((HOST, PORT), partial(_Handler, directory=str(ROOT / "client")))
    except OSError:
        sys.exit(f"[setup] Port {PORT} is busy (is Maki already running?). Close it or change PORT in riko/viewer.py.")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://{HOST}:{PORT}"
    print(f"[viewer] avatar: {avatar_path}", flush=True)
    print(f"[viewer] avatar page: {url}", flush=True)
    if open_browser:
        threading.Timer(0.6, _open_page, args=(url,)).start()


if __name__ == "__main__":
    import argparse

    from riko.config import load_config

    parser = argparse.ArgumentParser(description="Run the Maki browser app.")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    start(cfg, open_browser=not args.no_browser)
    print("[viewer] press Ctrl+C to stop", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nBye!")
