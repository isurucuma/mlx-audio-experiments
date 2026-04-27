"""
MLX-Audio — Kokoro TTS Playground
===================================
Kokoro is a lightweight 82M-parameter TTS model with 80+ preset voices
across multiple languages. It's the fastest of the three models and great
for rapid iteration — no reference audio or voice descriptions needed.

Voice naming convention:
  af_* = American English Female    am_* = American English Male
  bf_* = British English Female     bm_* = British English Male
  jf_* = Japanese Female            jm_* = Japanese Male
  zf_* = Chinese Female             zm_* = Chinese Male
  ff_* = French Female              ef_* = Spanish Female
  hf_* = Hindi Female               if_* = Italian Female

Run:
    uv run python kokoro_experiment.py
"""

import os
import numpy as np
import soundfile as sf
from dotenv import load_dotenv
from mlx_audio.tts.utils import load_model

load_dotenv()

hf_token = os.getenv("HF_TOKEN")
if hf_token:
    os.environ["HF_TOKEN"] = hf_token
else:
    print("Warning: HF_TOKEN not set in .env — downloads may be rate-limited.")


# ─────────────────────────────────────────────
# MODEL
# Tiny 82M model (~160MB). Downloads fast, inference is near real-time.
# ─────────────────────────────────────────────
MODEL_ID = "mlx-community/Kokoro-82M-bf16"


# ─────────────────────────────────────────────
# TEXT TO SPEAK
# ─────────────────────────────────────────────
TEXT = "Hello! This is the Kokoro text to speech model running on Apple Silicon. Isn't this amazing? I can't wait to see what you create with it!"


# ─────────────────────────────────────────────
# VOICE
# Uncomment to switch voices. See the full list below.
# American English Female: af_heart, af_alloy, af_aoede, af_bella, af_jessica,
#                          af_kore, af_nicole, af_nova, af_river, af_sarah, af_sky
# American English Male:   am_adam, am_echo, am_eric, am_fenrir, am_liam,
#                          am_michael, am_onyx, am_puck
# British English Female:  bf_alice, bf_emma, bf_isabella, bf_lily
# British English Male:    bm_daniel, bm_fable, bm_george, bm_lewis
# ─────────────────────────────────────────────
VOICE = "af_heart"
# VOICE = "am_michael"
# VOICE = "bf_emma"
# VOICE = "bm_george"


# ─────────────────────────────────────────────
# LANGUAGE CODE
# Must match the voice prefix — mixing will produce garbled audio.
#   "a" = American English   "b" = British English
#   "j" = Japanese           "z" = Chinese (Mandarin)
#   "e" = Spanish            "f" = French
#   "h" = Hindi              "i" = Italian
#   "p" = Portuguese
# ─────────────────────────────────────────────
LANG_CODE = "a"


# ─────────────────────────────────────────────
# SPEED
# 1.0 = natural pace. Range: 0.5 (slow) → 2.0 (fast)
# ─────────────────────────────────────────────
SPEED = 1.0


SAMPLE_RATE = 24000  # Kokoro outputs at 24kHz
OUTPUT_DIR  = "outputs/kokoro"


def generate(model, text, voice, speed=1.0, lang_code="a"):
    chunks = []
    for result in model.generate(text=text, voice=voice, speed=speed, lang_code=lang_code):
        chunks.append(np.array(result.audio))
        print(f"  RTF: {result.real_time_factor:.2f}x  |  duration: {result.audio_duration}")
    return np.concatenate(chunks) if len(chunks) > 1 else chunks[0]


def save(audio, path):
    sf.write(path, audio, SAMPLE_RATE)
    duration = len(audio) / SAMPLE_RATE
    print(f"Saved → {path}  ({duration:.2f}s)\n")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    from pathlib import Path
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {MODEL_ID}")
    model = load_model(MODEL_ID)
    print("Model ready.\n")

    # ── Experiment 1: Basic generation ───────────────────────────────────────
    # print("[ Experiment 1 ] Basic generation")
    # audio = generate(model, TEXT, VOICE, SPEED, LANG_CODE)
    # save(audio, f"{OUTPUT_DIR}/kokoro_basic.wav")

    # ── Experiment 2: American English voice comparison ───────────────────────
    # All American English voices on the same text — great for picking a favourite.
    # Uncomment to run:
    #
    # print("[ Experiment 2 ] American English voice sweep")
    # american_voices = [
    #     "af_heart", "af_alloy", "af_bella", "af_nicole", "af_nova", "af_sky",
    #     "am_adam", "am_echo", "am_michael", "am_puck",
    # ]
    # for voice in american_voices:
    #     print(f"  voice={voice}")
    #     audio = generate(model, TEXT, voice, lang_code="a")
    #     save(audio, f"{OUTPUT_DIR}/voice_{voice}.wav")

    # ── Experiment 3: British vs American accents ─────────────────────────────
    # Compare the same character type across accents.
    # Uncomment to run:
    #
    # print("[ Experiment 3 ] British vs American")
    # accent_pairs = {
    #     "american_female": ("af_nova",   "a"),
    #     "british_female":  ("bf_emma",   "b"),
    #     "american_male":   ("am_michael","a"),
    #     "british_male":    ("bm_george", "b"),
    # }
    # for label, (voice, lang) in accent_pairs.items():
    #     print(f"  {label} ({voice})")
    #     audio = generate(model, TEXT, voice, lang_code=lang)
    #     save(audio, f"{OUTPUT_DIR}/accent_{label}.wav")

    # ── Experiment 4: Speed comparison ───────────────────────────────────────
    # Same voice at different speeds.
    # Uncomment to run:
    #
    # print("[ Experiment 4 ] Speed comparison")
    # for spd in [0.75, 1.0, 1.25, 1.5]:
    #     print(f"  speed={spd}x")
    #     audio = generate(model, TEXT, "af_heart", speed=spd, lang_code="a")
    #     save(audio, f"{OUTPUT_DIR}/speed_{str(spd).replace('.', '_')}.wav")

    # ── Experiment 5: Longer text ─────────────────────────────────────────────
    # Uncomment to run:
    #
    print("[ Experiment 5 ] Longer text")
    long_text = (
        "Welcome to MLX Audio, running on Apple Silicon. "
        "This model generates speech directly on your Mac's Neural Engine, "
        "without any cloud API or internet connection required. "
        "The quality is surprisingly good for an on-device model of this size."
    )
    audio = generate(model, long_text, "af_heart", lang_code="a")
    save(audio, f"{OUTPUT_DIR}/kokoro_long.wav")
