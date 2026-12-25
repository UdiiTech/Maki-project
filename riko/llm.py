"""Her brain: send the chat so far to Ollama or OpenAI and get her reply.

The chat is saved to history_file after every turn, so she remembers it
next time. Delete that file to start fresh.
"""
import json
import os
import re
import time
from urllib.parse import urlparse

import requests
from openai import OpenAI

from riko.config import ROOT, need_key

_ACTION_RE = re.compile(r"\*[^*\n]{1,200}\*")
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U00002190-\U000021FF"
    "\U00002B00-\U00002BFF\U0000FE00-\U0000FE0F\U0000200D\U000020E3"
    "\U00002300-\U000023FF]"
)
_TAG_RE = re.compile(r"\[\s*(happy|pouty|shy|angry|sad|relaxed|neutral|excited)\s*\]", re.I)
_LEADING_TAG_RE = re.compile(r"^\s*\[\s*(happy|pouty|shy|angry|sad|relaxed|neutral|excited)\s*\]\s*", re.I)


def _ollama_base():
    """Return the local Ollama URL when OPENAI_BASE_URL points at Ollama, else None."""
    base = (os.getenv("OPENAI_BASE_URL") or "").strip().rstrip("/")
    if not base:
        return None
    parsed = urlparse(base)
    if parsed.port == 11434:
        path = parsed.path.rstrip("/")
        if path.endswith("/v1"):
            path = path[:-3]
        host = parsed.hostname or "127.0.0.1"
        if host.lower() == "localhost":
            host = "127.0.0.1"
        return f"{parsed.scheme or 'http'}://{host}:{parsed.port}{path}"
    return None


def check(cfg):
    if _ollama_base() is None:
        need_key("OPENAI_API_KEY", f"the LLM, model {cfg['model']}")
    else:
        print(f"[llm] using local Ollama for {cfg['model']} (direct answers, keep_alive={cfg.get('keep_alive', '24h')})")


def _chatml(messages):
    prompt = "".join(
        f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        for m in messages
    )
    return prompt + "<|im_start|>assistant\n<answer>"


def _local_options(extra=None):
    options = {"stop": ["</answer>"]}
    if extra:
        options.update(extra)
    return options


def _decode_json(response):
    response.encoding = "utf-8"
    return json.loads(response.content.decode("utf-8"))


def clean_reply(text):
    """Strip emojis, actions and tag noise; keep her reply short and spoken."""
    raw = str(text or "").strip()
    leading = _LEADING_TAG_RE.match(raw)
    emotion = leading.group(1).lower() if leading else None
    if leading:
        raw = raw[leading.end():]
    raw = _TAG_RE.sub(" ", raw)
    raw = _ACTION_RE.sub(" ", raw)
    raw = _EMOJI_RE.sub("", raw)
    raw = raw.replace("\ufffd", " ").replace("*", " ")
    raw = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", " ", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    raw = re.sub(r"^(Maki|Assistant)\s*:\s*", "", raw, flags=re.I)
    raw = raw.strip(" -–—")

    parts = [p.strip() for p in re.split(r"(?<!\.\.)(?<=[.!?])\s+", raw) if p.strip()]
    if parts:
        raw = " ".join(parts[:2]).strip()
    words = raw.split()
    if len(words) > 30:
        first = parts[0] if parts else raw
        if len(first.split()) <= 30:
            raw = first
        else:
            raw = " ".join(words[:30]).rstrip(",;:-–— ") + "."
    if not raw:
        raw = "Hmph. Don't just stare at me, senpai."

    if emotion in ("angry", "pouty"):
        emotion = "pouty"
    elif emotion in ("sad", "relaxed", "neutral"):
        emotion = "shy"
    elif emotion in ("happy", "excited"):
        emotion = "happy"
    if emotion not in ("happy", "pouty", "shy"):
        low = raw.lower()
        if re.search(r"\b(shy|blush|embarrass|don't look|dont look|w-wait|um+|eh)\b", low):
            emotion = "shy"
        elif re.search(r"\b(not like|whatever|baka|idiot|hmph|dummy|shut up|don't get|dont get|it's not|its not|tch|gee)\b", low):
            emotion = "pouty"
        elif re.search(r"\b(love|happy|glad|sweet|nice|thank|cute|wonderful|yay|of course)\b", low):
            emotion = "happy"
        else:
            emotion = "pouty"
    return raw, emotion


def warmup(cfg):
    """Load the local model once at startup so the first reply is not slowed by a cold load."""
    base = _ollama_base()
    if base is None:
        return
    t0 = time.perf_counter()
    try:
        response = requests.post(base + "/api/generate", json={
            "model": cfg["model"],
            "prompt": _chatml([{"role": "user", "content": "hi"}]),
            "raw": True,
            "stream": False,
            "keep_alive": cfg.get("keep_alive", "24h"),
            "options": _local_options({"num_predict": 32}),
        }, timeout=120)
        if response.status_code >= 400:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
        print(f"[llm] warmed up {cfg['model']} in {time.perf_counter() - t0:.2f}s", flush=True)
    except Exception as e:
        print(f"[llm] warmup failed ({e}); will try on first message", flush=True)


def _local_reply(messages, cfg):
    response = requests.post(_ollama_base() + "/api/generate", json={
        "model": cfg["model"],
        "prompt": _chatml(messages),
        "raw": True,
        "stream": False,
        "keep_alive": cfg.get("keep_alive", "24h"),
        "options": _local_options(),
    }, timeout=120)
    if response.status_code >= 400:
        raise RuntimeError(f"Ollama error {response.status_code}: {response.text[:300]}")
    text = (_decode_json(response).get("response") or "").strip()
    if text.endswith("</answer>"):
        text = text[:-len("</answer>")].strip()
    if not text:
        raise RuntimeError("LLM returned an empty reply")
    return text


def reply_turn(user_text, cfg):
    """Return {'text': cleaned reply, 'emotion': 'happy'|'pouty'|'shy'} and save history."""
    history_path = ROOT / cfg["history_file"]
    history = json.loads(history_path.read_text(encoding="utf-8-sig")) if history_path.exists() else []
    history.append({"role": "user", "content": user_text})
    messages = [{"role": "system", "content": cfg["system_prompt"]}, *history]

    if _ollama_base() is not None:
        answer = _local_reply(messages, cfg)
    else:
        response = OpenAI().responses.create(
            model=cfg["model"],
            instructions=cfg["system_prompt"],
            input=history,
        )
        answer = response.output_text

    cleaned, emotion = clean_reply(answer)
    history.append({"role": "assistant", "content": cleaned})
    history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"text": cleaned, "emotion": emotion}


def reply(user_text, cfg):
    return reply_turn(user_text, cfg)["text"]


if __name__ == "__main__":
    from riko.config import load_config
    cfg = load_config()
    check(cfg)
    result = reply_turn("Hi! Say something short.", cfg)
    print(f"Maki [{result['emotion']}]:", result["text"], flush=True)
