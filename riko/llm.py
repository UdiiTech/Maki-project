"""Her brain: send the chat so far to Ollama or OpenAI and get her reply.

The last memory_messages messages are saved to history_file after every turn,
so she remembers them next time. Delete that file to start fresh.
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
_THINK_BLOCK_RE = re.compile(r"(?is)<\s*think\s*>.*?<\s*/\s*think\s*>")
_THINK_OPEN_RE = re.compile(r"(?is)<\s*think\s*>.*$")
_THINK_TAG_RE = re.compile(r"(?i)<\s*/?\s*think(?:ing)?\s*>")
_EMPTY_THINK = "<" + "think" + ">" + "\n\n" + "<" + "/think" + ">" + "\n\n"
_ANSWER_TAG_RE = re.compile(r"(?i)<\s*/?\s*answer\s*>")
_REASONING_LEAK_RE = re.compile(r"(?i)\b(?:user|maki['’]s\s+character|i\s+need\s+to\s+respond)\b")
_SENTENCE_RE = re.compile(r"[^.!?。！？]+(?:[.!?。！？]+[」』）)\]】]*)?|[.!?。！？]+[」』）)\]】]*", re.S)

_LANGUAGE_INSTRUCTIONS = {
    "en": (
        "\n\nReply in natural conversational English. Call the person senpai naturally, "
        "never 'user', and never talk about yourself in the third person. Do not think aloud."
    ),
    "ja": (
        "\n\nReply in natural conversational Japanese. Write real Japanese using kanji, hiragana "
        "and katakana, with Japanese punctuation like 。！？. Use only Japanese; do not mix in "
        "English words, romaji, or translations. 重要：返答は日本語だけで書くこと。"
        "漢字・ひらがな・カタカナと日本語の句読点だけを使い、英単語やローマ字は絶対に使わないこと。"
        "例：ユーザー「こんにちは、マキ。元気？」→「やあ、先輩。元気だよ。」 "
        "Call the person 先輩 naturally, never 'user', and never talk about yourself in the third "
        "person. Do not think aloud."
    ),
}
_OUTPUT_ONLY_INSTRUCTION = (
    " Output only Maki's final spoken reply. Never write analysis, plans, or reasoning. "
    "Begin answering immediately; do not describe what you are doing."
)
_OUTPUT_FORMAT_INSTRUCTION = (
    " Output only Maki's final spoken reply inside "
    + "<" + "answer" + ">" + "..." + "<" + "/answer" + ">. "
    + "Never write analysis, plans, or reasoning. Begin answering immediately; do not describe what you are doing."
)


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
    return prompt + "<|im_start|>assistant\n" + _EMPTY_THINK + "<answer>"


def _memory_limit(cfg):
    try:
        return max(1, int(cfg.get("memory_messages", 12)))
    except (TypeError, ValueError):
        return 12


def _local_options(cfg, extra=None):
    options = {
        "stop": ["</answer>"],
        "temperature": float(cfg.get("temperature", 0.8)),
        "repeat_penalty": float(cfg.get("repeat_penalty", 1.15)),
        "num_predict": 180,
    }
    if extra:
        options.update(extra)
    return options


def _decode_json(response):
    response.encoding = "utf-8"
    return json.loads(response.content.decode("utf-8"))


def _strip_thinking(text):
    raw = _THINK_BLOCK_RE.sub(" ", str(text or ""))
    raw = _THINK_OPEN_RE.sub(" ", raw)
    raw = _THINK_TAG_RE.sub(" ", raw)
    raw = _ANSWER_TAG_RE.sub(" ", raw)
    return raw


def _has_reasoning_leak(text):
    raw = str(text or "")
    return bool(_REASONING_LEAK_RE.search(raw) or _THINK_TAG_RE.search(raw))


def _split_sentences(text):
    return [match.group(0).strip() for match in _SENTENCE_RE.finditer(str(text or "")) if match.group(0).strip()]


def clean_reply(text, lang="en"):
    """Strip thinking, emojis and actions; keep her reply short and spoken."""
    lang = "ja" if str(lang or "").lower().startswith("ja") else "en"
    raw = _strip_thinking(text).strip()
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

    parts = _split_sentences(raw)
    if parts:
        raw = ("".join(parts[:2]) if lang == "ja" else " ".join(parts[:2])).strip()
    words = raw.split()
    if lang != "ja" and len(words) > 30:
        first = parts[0] if parts else raw
        if len(first.split()) <= 30:
            raw = first
        else:
            raw = " ".join(words[:30]).rstrip(",;:-–— ") + "."
    if lang == "ja" and len(raw) > 140:
        raw = raw[:140].rstrip("、,;:–—- ") + "。"
    if not raw:
        raw = "うん、どうしたの、先輩。" if lang == "ja" else "Hmph. Don't just stare at me, senpai."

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
            "think": False,
            "keep_alive": cfg.get("keep_alive", "24h"),
            "options": _local_options(cfg, {"num_predict": 32}),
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
        "think": False,
        "keep_alive": cfg.get("keep_alive", "24h"),
        "options": _local_options(cfg),
    }, timeout=120)
    if response.status_code >= 400:
        raise RuntimeError(f"Ollama error {response.status_code}: {response.text[:300]}")
    text = (_decode_json(response).get("response") or "").strip()
    if text.endswith("</answer>"):
        text = text[:-len("</answer>")].strip()
    if not text:
        raise RuntimeError("LLM returned an empty reply")
    return text


def _generate_answer(messages, cfg, system_prompt):
    if _ollama_base() is not None:
        return _local_reply(messages, cfg)
    response = OpenAI().responses.create(
        model=cfg["model"],
        instructions=system_prompt,
        input=messages[1:],
        temperature=float(cfg.get("temperature", 0.8)),
    )
    return response.output_text


def _normalize_lang(value):
    return "ja" if str(value or "").strip().lower().startswith("ja") else "en"


def reply_turn(user_text, cfg, lang="en"):
    """Return {'text': cleaned reply, 'emotion': 'happy'|'pouty'|'shy'} and save history."""
    lang = _normalize_lang(lang)
    history_path = ROOT / cfg["history_file"]
    history = json.loads(history_path.read_text(encoding="utf-8-sig")) if history_path.exists() else []
    history.append({"role": "user", "content": user_text})
    limit = _memory_limit(cfg)
    recent_history = history[-limit:]
    base_prompt = cfg["system_prompt"] + _LANGUAGE_INSTRUCTIONS[lang]
    if _ollama_base() is not None:
        system_prompt = base_prompt + _OUTPUT_FORMAT_INSTRUCTION
    else:
        system_prompt = base_prompt + _OUTPUT_ONLY_INSTRUCTION
    messages = [{"role": "system", "content": system_prompt}, *recent_history]

    answer = ""
    for attempt in range(2):
        raw = _generate_answer(messages, cfg, system_prompt)
        if not _has_reasoning_leak(raw):
            answer = raw
            break
        print("[llm] reasoning leak detected; regenerating once", flush=True)
        if attempt == 1:
            answer = _strip_thinking(raw)

    cleaned, emotion = clean_reply(answer, lang=lang)
    if _has_reasoning_leak(cleaned) or not cleaned.strip():
        print("[llm] reasoning leak persisted; using safe fallback", flush=True)
        cleaned = "うん、もう一回言って、先輩。" if lang == "ja" else "Hmph. Say that again, senpai."
        emotion = "pouty"
    history.append({"role": "assistant", "content": cleaned})
    history = history[-limit:]
    history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"text": cleaned, "emotion": emotion}


def reply(user_text, cfg, lang="en"):
    return reply_turn(user_text, cfg, lang=lang)["text"]


if __name__ == "__main__":
    from riko.config import load_config
    cfg = load_config()
    check(cfg)
    result = reply_turn("Hi! Say something short.", cfg)
    print(f"Maki [{result['emotion']}]:", result["text"], flush=True)
