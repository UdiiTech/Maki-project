"""Her voice: turn her reply into a WAV clip (and WAV bytes for the browser app).

tts: sovits -> GPT-SoVITS API running on your PC
tts: fish   -> Fish Audio online
"""
import io
import os
import re
import sys

import requests
import soundfile as sf

from riko.config import ROOT, need_key

VOICE_FILE = ROOT / "client" / "audio" / "riko.wav"
VOICE_FILES = (VOICE_FILE, VOICE_FILE.with_name("riko_sentence.wav"))

_ACTION_RE = re.compile(r"\*[^*\n]{1,200}\*")
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U00002190-\U000021FF"
    "\U00002B00-\U00002BFF\U0000FE00-\U0000FE0F\U0000200D\U000020E3]+"
)
_PUNCT_REPLACE = {
    "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
    "\u2014": "-", "\u2013": "-", "\u2026": "...",
}


def speakable(text):
    """Keep only words for the voice: never read roleplay actions or emojis aloud."""
    cleaned = _ACTION_RE.sub(" ", str(text))
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    for old, new in _PUNCT_REPLACE.items():
        cleaned = cleaned.replace(old, new)
    cleaned = cleaned.replace("*", " ")
    cleaned = re.sub(r"[^\x00-\x7F]+", " ", cleaned)
    cleaned = re.sub(r"\(\s*[)\s]*\)", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s+([,.!?;:])", r"\1", cleaned)
    cleaned = re.sub(r",\s*([.!?])", r"\1", cleaned)
    return cleaned.strip()


def sentences(text):
    """Split a reply into cleaned sentences so each can be spoken immediately."""
    spoken = speakable(text) or "Hmm."
    parts = [part.strip() for part in re.split(r"(?<!\.\.)(?<=[.!?])\s+", spoken) if part.strip()]
    return parts or ["Hmm."]


def check(cfg):
    if cfg["tts"] == "fish":
        need_key("FISH_API_KEY", "tts: fish")
        return
    ref_audio = ROOT / cfg["sovits"]["ref_audio_path"]
    if not ref_audio.exists():
        sys.exit(f"[setup] Voice sample not found: {ref_audio}")
    duration = sf.info(ref_audio).duration
    print(f"[tts] reference voice: {ref_audio} ({duration:.2f}s)")
    if not 3.0 <= duration <= 10.0:
        sys.exit(f"[setup] Reference voice must be 3-10 seconds; {ref_audio} is {duration:.2f}s.")
    try:
        requests.head(cfg["sovits"]["url"], timeout=3)
    except requests.ConnectionError:
        sys.exit(f"[setup] GPT-SoVITS is not running at {cfg['sovits']['url']}. "
                 "Start its API first (python api_v2.py in your GPT-SoVITS folder), or use --tts fish.")
    print(f"[setup] GPT-SoVITS is running at {cfg['sovits']['url']}")


def _normalize(audio, cfg):
    data, sample_rate = sf.read(io.BytesIO(audio))
    if getattr(data, "ndim", 1) > 1:
        data = data.mean(axis=1)
    peak = float(abs(data).max()) if len(data) else 0.0
    if peak < 1e-4:
        raise RuntimeError(f"{cfg['tts']} returned silent audio; check its log")
    print(f"[tts] {cfg['tts']}: {len(data) / sample_rate:.1f}s of audio", flush=True)
    return data, sample_rate


def _save_audio(audio, cfg, output):
    data, sample_rate = _normalize(audio, cfg)
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, data, sample_rate)
    return output


def synthesize(text, cfg, speed=1.0):
    """Synthesize one cleaned sentence and return WAV bytes."""
    spoken = speakable(text) or "Hmm."
    audio = _fish(spoken, cfg["fish"]) if cfg["tts"] == "fish" else _sovits(spoken, cfg["sovits"], speed)
    data, sample_rate = _normalize(audio, cfg)
    out = io.BytesIO()
    sf.write(out, data, sample_rate, format="WAV", subtype="PCM_16")
    return out.getvalue()


def speak_sentence(sentence, cfg, output=VOICE_FILE, speed=1.0):
    spoken = speakable(sentence) or "Hmm."
    audio = _fish(spoken, cfg["fish"]) if cfg["tts"] == "fish" else _sovits(spoken, cfg["sovits"], speed)
    return _save_audio(audio, cfg, output)


def speak(text, cfg, speed=1.0):
    spoken = speakable(text)
    if spoken != str(text).strip():
        print(f"[tts] speaking cleaned text: {spoken}")
    if not spoken:
        spoken = "Hmm."
    return speak_sentence(spoken, cfg, VOICE_FILE, speed)


def _sovits(text, s, speed=1.0):
    response = requests.post(s["url"], json={
        "text": text,
        "text_lang": s["text_lang"],
        "ref_audio_path": str(ROOT / s["ref_audio_path"]),
        "prompt_text": s["prompt_text"],
        "prompt_lang": s["prompt_lang"],
        "speed_factor": max(0.5, min(2.0, float(speed))),
    }, timeout=120)
    response.raise_for_status()
    return response.content


def _fish(text, f):
    body = {"text": text, "format": "wav"}
    if f["voice_id"]:
        body["reference_id"] = f["voice_id"]
    response = requests.post(
        "https://api.fish.audio/v1/tts",
        headers={"Authorization": f"Bearer {os.getenv('FISH_API_KEY')}", "model": f["model"]},
        json=body,
        timeout=120,
    )
    response.raise_for_status()
    return response.content


if __name__ == "__main__":
    from riko.config import load_config
    cfg = load_config()
    if "--fish" in sys.argv:
        cfg["tts"] = "fish"
    check(cfg)
    print("Wrote", speak("If you can hear this, my voice is set up correctly.", cfg))
