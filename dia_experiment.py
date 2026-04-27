"""
MLX-Audio — Dia 1.6B Playground
=================================
Dia is built specifically for dialogue and non-verbal sounds. It natively
supports laughter, coughs, sighs, and multi-speaker conversation turns — things
no other model in this set can do out of the box.

Key features:
  [S1] / [S2]  — switch between two speaker voices in one generation
  (laughs)     — natural laughter mid-sentence
  (coughs)     — cough sounds
  (sighs)      — audible sighs
  (clears throat), (whispers), (gasps) — other non-verbal cues

Note: Dia outputs at 44.1kHz (higher than Kokoro/Chatterbox/Qwen3 at 24kHz).

Run:
    uv run python dia_experiment.py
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
# fp16  → best quality, ~4 GB RAM
# 6bit  → good quality, ~2.5 GB RAM, faster load
# ─────────────────────────────────────────────
MODEL_ID = "mlx-community/Dia-1.6B-fp16"
# MODEL_ID = "mlx-community/Dia-1.6B-6bit"


# ─────────────────────────────────────────────
# TEXT
# Dia understands [S1]/[S2] speaker tags and non-verbal cues like (laughs).
# For single-speaker output, just write plain text — no tags needed.
# ─────────────────────────────────────────────
TEXT = "[S1] Hello! This is the Dia text to speech model. [S2] Wow, it actually supports two speakers? [S1] It does! And it can even laugh. (laughs)"


# ─────────────────────────────────────────────
# GENERATION SETTINGS
# temperature: 1.0-1.5 works best for Dia (it was trained at 1.3)
#   lower → more predictable delivery
#   higher → more natural variation, occasional instability
# top_p: nucleus sampling threshold (0.9-0.99 recommended)
# ─────────────────────────────────────────────
TEMPERATURE = 1.3
TOP_P       = 0.95


# ─────────────────────────────────────────────
# REFERENCE AUDIO (optional — for voice cloning)
# Provide a WAV clip to guide the voice character of [S1].
# Leave as None to use Dia's default voices.
# ─────────────────────────────────────────────
REF_AUDIO = "my_voice.wav"
REF_TEXT  = "hello, this is voice recorded through audacity just to try out how the voice cloning works with the DIA model."  # Transcript of the reference audio (helps alignment)
# REF_AUDIO = "my_voice.wav"
# REF_TEXT  = "This is what I said in the reference recording."


SAMPLE_RATE = 44100  # Dia outputs at 44.1kHz
OUTPUT_DIR  = "outputs/dia"


def generate(model, text, temperature=1.3, top_p=0.95, ref_audio=None, ref_text=None):
    chunks = []
    kwargs = dict(text=text, temperature=temperature, top_p=top_p)
    if ref_audio is not None:
        kwargs["ref_audio"] = ref_audio
        kwargs["ref_text"] = ref_text
    for result in model.generate(**kwargs):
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

    # ── Experiment 1: Two-speaker dialogue with laughter ─────────────────────
    # print("[ Experiment 1 ] Two-speaker dialogue")
    # audio = generate(model, TEXT, temperature=TEMPERATURE, top_p=TOP_P, ref_audio=REF_AUDIO, ref_text=REF_TEXT)
    # save(audio, f"{OUTPUT_DIR}/dia_basic.wav")

    # ── Experiment 2: Non-verbal cues showcase ────────────────────────────────
    # Hear all supported non-verbal sounds in one clip.
    # Uncomment to run:
    #
    # print("[ Experiment 2 ] Non-verbal cues")
    # nonverbal_text = (
    #     "[S1] Let me think about that for a second. (sighs) "
    #     "Yeah, I'm not sure. (clears throat) "
    #     "Actually wait, I just remembered! (gasps) "
    #     "Oh that's hilarious. (laughs) "
    #     "Sorry, I shouldn't laugh. (coughs)"
    # )
    # audio = generate(model, nonverbal_text)
    # save(audio, f"{OUTPUT_DIR}/dia_nonverbal.wav")

    # ── Experiment 3: Multi-turn dialogue ────────────────────────────────────
    # A longer back-and-forth conversation between two speakers.
    # Uncomment to run:
    #
    # print("[ Experiment 3 ] Multi-turn dialogue")
    # dialogue = (
    #     "[S1] Did you hear about the new AI models running locally on a MacBook? "
    #     "[S2] No way, that's actually possible? "
    #     "[S1] Absolutely. No internet, no API, everything on-device. (laughs) "
    #     "[S2] That's incredible. How's the quality? "
    #     "[S1] Honestly? Better than I expected. (sighs) It's come a long way."
    # )
    # audio = generate(model, dialogue)
    # save(audio, f"{OUTPUT_DIR}/dia_dialogue.wav")

    # ── Experiment 4: Single speaker, plain text ──────────────────────────────
    # Dia works fine without speaker tags — just plain narration.
    # Uncomment to run:
    #
    print("[ Experiment 4 ] Single speaker narration")
    narration = (
        "Welcome to MLX Audio, running entirely on Apple Silicon. "
        "This model generates speech directly on your Mac's Neural Engine, "
        "without any cloud API or internet connection required."
    )
    audio = generate(model, narration, temperature=1.1, ref_audio=REF_AUDIO, ref_text=REF_TEXT)
    save(audio, f"{OUTPUT_DIR}/dia_narration.wav")

    # ── Experiment 5: Temperature comparison ─────────────────────────────────
    # Dia is sensitive to temperature. Compare 1.0 vs 1.3 vs 1.5.
    # Uncomment to run:
    #
    # print("[ Experiment 5 ] Temperature comparison")
    # text = "[S1] This is a test of how temperature affects the delivery. (laughs) Interesting, right?"
    # for temp in [1.0, 1.3, 1.5]:
    #     print(f"  temperature={temp}")
    #     audio = generate(model, text, temperature=temp)
    #     save(audio, f"{OUTPUT_DIR}/dia_temp_{str(temp).replace('.', '_')}.wav")
