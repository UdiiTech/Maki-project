"""Her ears: record your voice (push-to-talk) and turn it into text.

asr: local -> Faster-Whisper on your PC
asr: groq  -> Groq's online Whisper
"""
import io
import math
import os
import re
import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd
import soundfile as sf

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from faster_whisper import WhisperModel
from faster_whisper.vad import get_vad_model
from openai import OpenAI

from riko.config import ROOT, need_key

SAMPLE_RATE = 16000                # what Whisper expects
WHISPER_MODEL = "base.en"          # bigger = more accurate, slower: small.en, medium.en
WHISPER_DEVICE = "cpu"             # "cuda" for an NVIDIA GPU (needs CUDA + cuDNN)
JA_WHISPER_MODEL = "small"         # multilingual model, CPU-only for Japanese input
GROQ_MODEL = "whisper-large-v3-turbo"
PREROLL_SECONDS = 0.6              # keep the instant before Enter, so the first sound is not clipped
TAIL_SECONDS = 0.25                # keep recording briefly after Enter, so the last word is not clipped
MIN_SECONDS = 0.15
QUIET_PEAK = 0.08                  # below this, boost quietly-spoken input for recognition
TARGET_PEAK = 0.5
MAX_GAIN = 100.0
BLOCK = 1024
SILERO_FRAME = 512                 # Silero VAD processes 32 ms frames at 16 kHz
SILERO_THRESHOLD = 0.5
MIN_SPEECH_SECONDS = 0.4           # continuous speech required before a clip counts
MIN_SPEECH_RATIO = 0.15            # reject long noisy clips that only contain a brief speech blip
WHISPER_NO_SPEECH_MAX = 0.55       # ignore low-speech-probability Whisper segments
WHISPER_LOGPROB_MIN = -0.9         # ignore low-confidence Whisper segments
WHISPER_VAD_PARAMS = {
    "threshold": SILERO_THRESHOLD,
    "min_speech_duration_ms": int(MIN_SPEECH_SECONDS * 1000),
    "min_silence_duration_ms": 400,
    "speech_pad_ms": 200,
}
JUNK_TEXTS = {
    "you", "thank you", "thank you very much", "thank you so much", "thanks",
    "thanks for watching", "thank you for watching", "please subscribe", "subscribe",
    "bye", "bye bye", "goodbye", "you you",
}

_whisper = None  # English Faster-Whisper model, loaded once by check()
_ja_whisper = None  # multilingual Faster-Whisper small, loaded lazily for Japanese
_input_device = None
_transcribe_lock = threading.Lock()


def _devices():
    for index, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] > 0:
            name = " ".join(str(device["name"]).split())
            try:
                api = sd.query_hostapis(device["hostapi"])["name"]
            except Exception:
                api = "?"
            yield index, device, name, api


def _select_input(setting):
    devices = sd.query_devices()
    default_input = sd.default.device[0]

    def valid(index):
        return 0 <= index < len(devices) and devices[index]["max_input_channels"] > 0

    text = ("default" if setting is None else str(setting)).strip()
    if text.lower() in ("", "default"):
        if not valid(default_input):
            raise RuntimeError("No default input device found. Check Windows sound settings.")
        return int(default_input)
    if text.lstrip("+-").isdigit():
        index = int(text)
        if not valid(index):
            raise RuntimeError(f"Microphone device index {index} is not an input device. See [asr] list above.")
        return index
    needle = " ".join(text.split()).lower()
    for index, device, name, _ in _devices():
        if needle in name.lower():
            return index
    raise RuntimeError(f"Microphone {setting!r} not found. Put an index or part of a name in 'microphone' in character_config.yaml.")


def check(cfg):
    global _whisper, _input_device
    print("[asr] input devices:")
    default_input = sd.default.device[0]
    for index, device, name, api in _devices():
        marker = "  <-- default" if index == default_input else ""
        print(f"[asr]   [{index:>2}] {name}  ({api}, {int(device['max_input_channels'])} ch){marker}")
    _input_device = _select_input(cfg.get("microphone", "default"))
    name = " ".join(str(sd.query_devices(_input_device)["name"]).split())
    print(f"[asr] microphone: [{_input_device}] {name}  (change 'microphone' in character_config.yaml to pick another)")

    if cfg["asr"] == "groq":
        need_key("GROQ_API_KEY", "asr: groq")
    else:
        print(f"[asr] loading Faster-Whisper {WHISPER_MODEL} on {WHISPER_DEVICE} (first run downloads it)...")
        _whisper = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type="int8")
    get_vad_model()
    print("[asr] Silero VAD ready")
    print(f"[asr] Japanese input uses multilingual Faster-Whisper {JA_WHISPER_MODEL} on cpu (loaded on first Japanese clip)")


def _resample(audio, source_rate):
    if source_rate == SAMPLE_RATE or len(audio) < 2:
        return audio.astype(np.float32)
    count = max(1, int(round(len(audio) * SAMPLE_RATE / source_rate)))
    old_times = np.arange(len(audio), dtype=np.float64) / source_rate
    new_times = np.arange(count, dtype=np.float64) / SAMPLE_RATE
    return np.interp(new_times, old_times, audio).astype(np.float32)


def record(cfg=None):
    """Push-to-talk: Enter to start, Enter to stop. Returns WAV bytes, or None if nothing was recorded."""
    cfg = cfg or {}
    device = _input_device if _input_device is not None else _select_input(cfg.get("microphone", "default"))
    info = sd.query_devices(device)
    rate = int(round(info["default_samplerate"] or SAMPLE_RATE))

    ring = deque(maxlen=max(2, math.ceil(PREROLL_SECONDS * rate / BLOCK) + 1))
    chunks = []
    recording = False
    lock = threading.Lock()

    def callback(indata, frames, time_info, status):
        block = indata.copy()
        with lock:
            if recording:
                chunks.append(block)
            else:
                ring.append(block)

    stream = sd.InputStream(device=device, channels=1, dtype="float32", samplerate=rate,
                            blocksize=BLOCK, callback=callback)
    with stream:
        input("\nPress ENTER to talk...")
        with lock:
            chunks.extend(ring)
            recording = True
        started = time.monotonic()
        try:
            input("Recording... press ENTER to stop")
            time.sleep(TAIL_SECONDS)
        finally:
            with lock:
                recording = False
                recorded = list(chunks)
    spoken_for = time.monotonic() - started - TAIL_SECONDS
    if not recorded or spoken_for < MIN_SECONDS:
        print(f"[asr] recording too short ({max(0.0, spoken_for):.2f}s); try again")
        return None

    audio = _resample(np.concatenate(recorded, axis=0).reshape(-1), rate)
    duration = len(audio) / SAMPLE_RATE
    if len(audio) == 0:
        return None

    rms = float(np.sqrt(np.mean(np.square(audio))))
    peak = float(np.max(np.abs(audio)))
    peak_db = 20 * math.log10(max(peak, 1e-6))
    rms_db = 20 * math.log10(max(rms, 1e-6))

    raw_path = ROOT / cfg.get("recordings_dir", "recordings") / "last_recording.wav"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(raw_path, audio, SAMPLE_RATE, subtype="PCM_16")
    print(f"[asr] recorded {duration:.2f}s | peak {peak_db:.1f} dBFS | rms {rms_db:.1f} dBFS | saved {raw_path}")

    asr_audio = audio
    if peak <= 1e-4:
        print("[asr] input is silent — check the microphone and Windows input volume")
    elif peak < QUIET_PEAK:
        gain = min(MAX_GAIN, TARGET_PEAK / peak)
        asr_audio = np.clip(audio * gain, -1.0, 1.0).astype(np.float32)
        print(f"[asr] quiet input, boosted x{gain:.1f} for recognition")

    wav = io.BytesIO()
    sf.write(wav, asr_audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return wav.getvalue()


def _silero_speech_stats(audio):
    """Return (longest continuous speech s, total speech s, peak probability) from Silero VAD."""
    if len(audio) == 0:
        return 0.0, 0.0, 0.0
    padded = np.pad(audio.astype(np.float32), (0, (-len(audio)) % SILERO_FRAME))
    probs = get_vad_model()(padded).reshape(-1)
    best = run = total = 0
    for prob in probs:
        if float(prob) >= SILERO_THRESHOLD:
            run += 1
            total += 1
            if run > best:
                best = run
        else:
            run = 0
    frame_seconds = SILERO_FRAME / SAMPLE_RATE
    peak = float(probs.max()) if len(probs) else 0.0
    return best * frame_seconds, total * frame_seconds, peak


def _silero_continuous_speech(audio):
    """Return (longest continuous speech seconds, peak probability) from Silero VAD."""
    longest, _, peak = _silero_speech_stats(audio)
    return longest, peak


def _is_junk_transcript(text, no_speech_prob, avg_logprob):
    normalized = re.sub(r"[^a-z0-9' ]+", " ", str(text or "").lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return (
        normalized in JUNK_TEXTS
        and (no_speech_prob >= 0.3 or avg_logprob <= -0.75)
    )


def _local_model(language):
    global _whisper, _ja_whisper
    if language == "ja":
        if _ja_whisper is None:
            print(
                f"[asr] loading multilingual Faster-Whisper {JA_WHISPER_MODEL} on cpu for Japanese...",
                flush=True,
            )
            _ja_whisper = WhisperModel(JA_WHISPER_MODEL, device="cpu", compute_type="int8")
        return _ja_whisper
    if _whisper is None:
        raise RuntimeError("ASR model is not loaded; call asr.check(cfg) first")
    return _whisper


def _normalize_language(value):
    language = str(value or "en").strip().lower()
    if language.startswith("ja"):
        return "ja"
    return language.split("-")[0] or "en"


def transcribe(wav_bytes, cfg, language=None):
    language = _normalize_language(language or cfg.get("asr_language", "en"))
    if cfg["asr"] == "groq" and language != "ja":
        groq = OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url="https://api.groq.com/openai/v1")
        text = groq.audio.transcriptions.create(
            model=GROQ_MODEL, file=("you.wav", wav_bytes), language=language, response_format="json"
        ).text
    else:
        model = _local_model(language)
        with _transcribe_lock:
            segments, _ = model.transcribe(
                io.BytesIO(wav_bytes),
                language=language,
                vad_filter=True,
                vad_parameters=WHISPER_VAD_PARAMS,
                condition_on_previous_text=False,
            )
            kept = []
            for segment in segments:
                segment_text = (segment.text or "").strip()
                if not segment_text:
                    continue
                no_speech = float(getattr(segment, "no_speech_prob", 0.0) or 0.0)
                avg_logprob = float(getattr(segment, "avg_logprob", 0.0) or 0.0)
                if no_speech > WHISPER_NO_SPEECH_MAX:
                    print(f"[asr] ignored low-speech segment (no_speech_prob={no_speech:.2f}): {segment_text!r}", flush=True)
                    continue
                if avg_logprob < WHISPER_LOGPROB_MIN:
                    print(f"[asr] ignored low-confidence segment (avg_logprob={avg_logprob:.2f}): {segment_text!r}", flush=True)
                    continue
                if _is_junk_transcript(segment_text, no_speech, avg_logprob):
                    print(f"[asr] ignored noise transcript: {segment_text!r}", flush=True)
                    continue
                kept.append(segment_text)
            text = " ".join(kept)
    return text.strip()


def transcribe_audio(wav_bytes, cfg, language=None):
    """Transcribe WAV bytes captured by the browser, boosting quiet microphones."""
    language = _normalize_language(language or cfg.get("asr_language", "en"))
    try:
        data, source_rate = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        if getattr(data, "ndim", 1) > 1:
            data = data.mean(axis=1)
        if source_rate != SAMPLE_RATE:
            data = _resample(data, source_rate)
        if len(data) == 0:
            return ""
        peak = float(np.max(np.abs(data)))
        duration = len(data) / SAMPLE_RATE
        if peak <= 1e-4:
            print(f"[asr] captured {duration:.2f}s of silence", flush=True)
            return ""
        speech_seconds, total_speech_seconds, peak_prob = _silero_speech_stats(data)
        required_speech = max(MIN_SPEECH_SECONDS, duration * MIN_SPEECH_RATIO)
        if speech_seconds < MIN_SPEECH_SECONDS or total_speech_seconds < required_speech:
            print(
                f"[asr] ignored noise clip: Silero longest {speech_seconds:.2f}s, total {total_speech_seconds:.2f}s "
                f"(need {MIN_SPEECH_SECONDS:.1f}s continuous / {required_speech:.2f}s total; peak p={peak_prob:.2f})",
                flush=True,
            )
            return ""
        if peak < QUIET_PEAK:
            gain = min(MAX_GAIN, TARGET_PEAK / peak)
            data = np.clip(data * gain, -1.0, 1.0).astype(np.float32)
            print(f"[asr] quiet input, boosted x{gain:.1f}", flush=True)
        print(
            f"[asr] captured {duration:.2f}s | peak {20 * math.log10(max(peak, 1e-6)):.1f} dBFS "
            f"| Silero speech {speech_seconds:.2f}s / {total_speech_seconds:.2f}s total (p={peak_prob:.2f})",
            flush=True,
        )
        out = io.BytesIO()
        sf.write(out, data, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        return transcribe(out.getvalue(), cfg, language=language)
    except Exception as e:
        print(f"[asr] could not decode audio: {e}", flush=True)
        return ""


if __name__ == "__main__":
    # Talk into your mic and see what she hears: uv run python -m riko.asr
    from riko.config import load_config
    cfg = load_config()
    check(cfg)
    recording = record(cfg)
    if recording is not None:
        print("You said:", transcribe(recording, cfg))
