"""
MLX-Audio — Chatterbox TTS Playground
======================================
Chatterbox is an expressive TTS model that produces natural-sounding speech
with controllable emotion intensity. It uses a reference audio clip to set the
voice character (for voice cloning later).

Activate your venv first:
    source .venv/bin/activate

Then run:
    python tts_experiment.py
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
# These lowercase variants include a bundled default voice (conds.safetensors)
# so they work without a reference audio file.
#
# fp16  → best quality, ~3-4 GB RAM
# 8bit  → slightly lower quality, ~2 GB RAM, faster load
# 4bit  → most compressed, ~1.5 GB RAM
# ─────────────────────────────────────────────
MODEL_ID = "mlx-community/chatterbox-fp16"
# MODEL_ID = "mlx-community/chatterbox-8bit"
# MODEL_ID = "mlx-community/chatterbox-4bit"


# ─────────────────────────────────────────────
# TEXT TO SPEAK
# Chatterbox responds well to natural punctuation.
# It does NOT use special tags like [laughs] — expressiveness
# comes from the exaggeration parameter and punctuation cues.
# ─────────────────────────────────────────────
TEXT = "Hello! This is the Chatterbox text to speech model running on Apple Silicon. Isn't this amazing? I can't wait to see what you create with it!"


# ─────────────────────────────────────────────
# EXPRESSIVENESS
# exaggeration: controls emotion intensity
#   0.0 → flat/neutral delivery
#   0.5 → natural, conversational (good default)
#   1.0 → highly dramatic/expressive
#
# cfg_weight: classifier-free guidance strength
#   0.0 → no guidance (more varied/creative)
#   0.5 → balanced (default)
#   1.0 → strong guidance (more faithful to prompt style)
# ─────────────────────────────────────────────
EXAGGERATION = 0.5
CFG_WEIGHT   = 0.5


# ─────────────────────────────────────────────
# SAMPLING PARAMETERS
# temperature: randomness of generation
#   lower → more deterministic/consistent
#   higher → more varied between runs
# ─────────────────────────────────────────────
TEMPERATURE = 0.8


# ─────────────────────────────────────────────
# REFERENCE AUDIO (optional — for voice cloning later)
# Leave as None to use the model's built-in default voice.
# Set to a WAV file path to clone that voice.
# ─────────────────────────────────────────────
REF_AUDIO = None
# REF_AUDIO = "my_voice.wav"


SAMPLE_RATE = 24000  # Chatterbox outputs at 24kHz
OUTPUT_DIR  = "outputs/chatterbox"


def generate(model, text, exaggeration=0.5, cfg_weight=0.5, temperature=0.8, ref_audio=None):
    chunks = []
    kwargs = dict(
        text=text,
        exaggeration=exaggeration,
        cfg_weight=cfg_weight,
        temperature=temperature,
    )
    if ref_audio is not None:
        kwargs["ref_audio"] = ref_audio
    for result in model.generate(**kwargs):
        chunks.append(result.audio)
        print(f"  RTF: {result.real_time_factor:.2f}x  |  duration: {result.audio_duration}")
    return np.array(chunks[0]) if len(chunks) == 1 else np.concatenate([np.array(c) for c in chunks])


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
    # The simplest usage — just speak some text.~
    # print("[ Experiment 1 ] Basic generation")
    # audio = generate(model, TEXT, exaggeration=EXAGGERATION, cfg_weight=CFG_WEIGHT)
    # save(audio, f"{OUTPUT_DIR}/chatterbox_basic.wav")

    # ── Experiment 2: Exaggeration sweep ─────────────────────────────────────
    # Hear how exaggeration changes the emotional delivery.
    # Uncomment to run:
    #
    # print("[ Experiment 2 ] Exaggeration sweep")
    # text = "I cannot believe this is actually working. This is absolutely incredible!"
    # for exag in [0.1, 0.5, 1.0]:
    #     print(f"  exaggeration={exag}")
    #     audio = generate(model, text, exaggeration=exag)
    #     save(audio, f"{OUTPUT_DIR}/exag_{str(exag).replace('.', '_')}.wav")

    # ── Experiment 3: Different emotional tones via punctuation ──────────────
    # Chatterbox picks up on punctuation and sentence structure for tone.
    # Uncomment to run:
    #
    # print("[ Experiment 3 ] Tonal variety")
    # samples = {
    #     "excited":    "Oh wow, this is amazing! I can't believe how well this works!",
    #     "calm":       "This is a calm and measured statement. Everything is perfectly fine.",
    #     "curious":    "Hmm, that's interesting. I wonder what happens if we push this further?",
    #     "whispering": "Okay... listen carefully. I'm going to tell you a secret. Come closer.",
    # }
    # for label, text in samples.items():
    #     print(f"  tone={label}")
    #     audio = generate(model, text, exaggeration=0.7)
    #     save(audio, f"{OUTPUT_DIR}/tone_{label}.wav")

    # ── Experiment 4: Longer paragraph ───────────────────────────────────────
    # Uncomment to run:
    #
    print("[ Experiment 4 ] Longer text")
    long_text = (
        "Welcome to MLX Audio, running on Apple Silicon. "
        "This model generates speech directly on your Mac's Neural Engine, "
        "without any cloud API or internet connection required. "
        "The quality is surprisingly good for an on-device model of this size."
    )
    audio = generate(model, long_text, exaggeration=0.5)
    save(audio, f"{OUTPUT_DIR}/chatterbox_long.wav")
