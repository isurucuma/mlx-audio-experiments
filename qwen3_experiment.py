"""
MLX-Audio — Qwen3-TTS VoiceDesign Playground
==============================================
Qwen3-TTS VoiceDesign lets you describe the voice you want in plain English
(gender, age, pitch, tone, accent, emotion) and generates speech matching
that description — no reference audio needed.

Run:
    uv run python qwen3_experiment.py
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
# VoiceDesign variant: describe the voice in plain text via INSTRUCT.
# ~4-5 GB RAM at bf16. First run downloads ~3.5GB.
# ─────────────────────────────────────────────
MODEL_ID = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16"


# ─────────────────────────────────────────────
# TEXT TO SPEAK
# Use the same text as chatterbox_experiment.py to compare outputs.
# ─────────────────────────────────────────────
TEXT = "Hello! This is the Qwen3 text to speech model running on Apple Silicon. Isn't this amazing? I can't wait to see what you create with it!"


# ─────────────────────────────────────────────
# VOICE DESIGN (the key feature of this model)
# Describe any voice you want in plain English.
# You can specify: gender, age, pitch, pace, tone, accent, emotion, style.
# ─────────────────────────────────────────────
INSTRUCT = "A warm, friendly male voice with a medium pitch, speaking at a natural conversational pace."

# More examples to try:
# INSTRUCT = "A young cheerful female voice with a high pitch and upbeat energy."
# INSTRUCT = "An authoritative male voice, deep and slow, like a documentary narrator."
# INSTRUCT = "A calm, soothing female voice with a slight British accent, speaking softly."
# INSTRUCT = "An energetic and enthusiastic young male voice with fast-paced delivery."
# INSTRUCT = "A wise elderly male voice, slow and measured, with gravitas."


# ─────────────────────────────────────────────
# GENERATION SETTINGS
# ─────────────────────────────────────────────
TEMPERATURE  = 0.9   # 0.5 (consistent) → 1.0 (varied between runs)
LANG_CODE    = "auto"  # "auto", "english", "chinese", "japanese", "korean"


SAMPLE_RATE = 24000  # Qwen3-TTS outputs at 24kHz
OUTPUT_DIR  = "outputs/qwen3"


def generate(model, text, instruct, temperature=0.9, lang_code="auto"):
    chunks = []
    for result in model.generate(
        text=text,
        instruct=instruct,
        temperature=temperature,
        lang_code=lang_code,
    ):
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

    # ── Experiment 1: Basic voice design ─────────────────────────────────────
    # Generate speech with the voice described in INSTRUCT above.
    # print("[ Experiment 1 ] Basic voice design")
    # print(f"  Voice: {INSTRUCT}")
    # audio = generate(model, TEXT, INSTRUCT, temperature=TEMPERATURE)
    # save(audio, f"{OUTPUT_DIR}/qwen3_basic.wav")

    # ── Experiment 2: Compare different voice personas ────────────────────────
    # Generate the same text with very different described voices.
    # Uncomment to run:
    #
    # print("[ Experiment 2 ] Voice persona comparison")
    # personas = {
    #     "narrator":  "A deep authoritative male voice, slow and calm, like a documentary narrator.",
    #     "cheerful":  "A young cheerful female voice, bright and upbeat with high pitch.",
    #     "whispery":  "A soft, intimate female voice speaking in a gentle whisper-like tone.",
    #     "energetic": "An energetic enthusiastic young male voice with fast-paced lively delivery.",
    # }
    # for label, instruct in personas.items():
    #     print(f"  persona={label}")
    #     audio = generate(model, TEXT, instruct)
    #     save(audio, f"{OUTPUT_DIR}/qwen3_persona_{label}.wav")

    # ── Experiment 3: Same voice, different emotions ──────────────────────────
    # Keep the voice consistent but vary the emotional instruction.
    # Uncomment to run:
    #
    # print("[ Experiment 3 ] Emotion variation")
    # base_voice = "A young male voice with a medium pitch"
    # emotions = {
    #     "excited": f"{base_voice}, speaking with excitement and enthusiasm.",
    #     "sad":     f"{base_voice}, speaking slowly with a melancholic, sad tone.",
    #     "angry":   f"{base_voice}, speaking firmly with clear frustration.",
    #     "calm":    f"{base_voice}, speaking in a relaxed, composed manner.",
    # }
    # for emotion, instruct in emotions.items():
    #     print(f"  emotion={emotion}")
    #     audio = generate(model, "I just found out what happened. It changes everything.", instruct)
    #     save(audio, f"{OUTPUT_DIR}/qwen3_emotion_{emotion}.wav")

    # ── Experiment 4: Temperature effect ─────────────────────────────────────
    # Same voice description, same text — different temperature values.
    # Higher temperature = more natural variation between runs.
    # Uncomment to run:
    #
    print("[ Experiment 4 ] Temperature comparison")
    instruct = "A clear, neutral female voice at a steady conversational pace."
    for temp in [0.5, 0.9]:
        print(f"  temperature={temp}")
        audio = generate(model, TEXT, instruct, temperature=temp)
        save(audio, f"{OUTPUT_DIR}/qwen3_temp_{str(temp).replace('.', '_')}.wav")
