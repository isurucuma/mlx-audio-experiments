"""
MLX-Audio — Fish Audio S2 Pro Playground
==========================================
Fish Audio S2 Pro benchmarks above every other open-source TTS model tested in
2025/2026, with an 81.88% win rate against GPT-4o-mini-tts. It supports 80+
languages, 15,000+ inline prosody/emotion tags, multi-speaker turns, voice
cloning from a reference audio clip, and runs on Apple Silicon via MLX.

Inline tag format: [tag] placed directly before the word/phrase it applies to.
Common tags: [whisper], [laugh], [chuckle], [clearing throat], [excited],
             [sad], [angry], [pause], [fast], [slow]

Multi-speaker format: <|speaker:0|> text <|speaker:1|> text ...

Note: Fish S2 Pro outputs at 44.1kHz.

Run:
    uv run python fish_experiment.py
"""

import os
import numpy as np
import soundfile as sf
from dotenv import load_dotenv
from mlx_audio.tts.utils import load_model
from mlx_audio.utils import load_audio

load_dotenv()

hf_token = os.getenv("HF_TOKEN")
if hf_token:
    os.environ["HF_TOKEN"] = hf_token
else:
    print("Warning: HF_TOKEN not set in .env — downloads may be rate-limited.")


# ─────────────────────────────────────────────
# MODEL
# Use the official mlx-community conversions (both include codec.safetensors).
# 8bit  → ~5 GB RAM, good quality
# bf16  → ~9 GB RAM, best quality (sharded into 2 files, slower to download)
# ─────────────────────────────────────────────
MODEL_ID = "mlx-community/fish-audio-s2-pro-8bit"
# MODEL_ID = "mlx-community/fish-audio-s2-pro-bf16"


# ─────────────────────────────────────────────
# TEXT TO SPEAK
# Drop inline tags anywhere in the text. No closing tag needed.
# ─────────────────────────────────────────────
TEXT = "Hello! This is Fish Audio S2 Pro running on Apple Silicon. [excited] The quality is remarkable. [pause] And it supports inline emotion tags right in the text."


# ─────────────────────────────────────────────
# GENERATION SETTINGS
# temperature: 0.7-0.9 is the recommended range
# top_p / top_k: control nucleus and top-k sampling
# speed: playback speed multiplier (0.5 slow → 2.0 fast)
# ─────────────────────────────────────────────
TEMPERATURE = 0.8
TOP_P       = 0.8
TOP_K       = 30
SPEED       = 1.0


# ─────────────────────────────────────────────
# REFERENCE AUDIO (optional — for voice cloning)
# Provide a WAV clip to clone that voice into the output.
# Leave as None to use the model's default voice.
# ─────────────────────────────────────────────
REF_AUDIO = "my_voice.wav"
REF_TEXT  = "hello, this is voice recorded through audacity just to try out how the voice cloning works with the DIA model."  # Transcript of the reference audio (helps alignment)

# REF_AUDIO = "my_voice.wav"
# REF_TEXT  = "This is what I said in the reference recording."


SAMPLE_RATE = 44100  # Fish S2 Pro outputs at 44.1kHz
OUTPUT_DIR  = "outputs/fish"


def generate(model, text, temperature=0.8, top_p=0.8, top_k=30, speed=1.0,
             ref_audio=None, ref_text=None):
    chunks = []
    kwargs = dict(
        text=text,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        speed=speed,
    )
    if ref_audio is not None:
        if isinstance(ref_audio, str):
            ref_audio = load_audio(ref_audio, sample_rate=SAMPLE_RATE)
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

    # ── Experiment 1: Basic generation with inline tags ───────────────────────
    print("[ Experiment 1 ] Basic generation with inline tags")
    audio = generate(model, TEXT, temperature=0.6, top_p=0.6, speed=1.0, ref_audio=REF_AUDIO, ref_text=REF_TEXT)
    save(audio, f"{OUTPUT_DIR}/fish_basic.wav")

    # ── Experiment 2: Emotion tag showcase ───────────────────────────────────
    # Hear multiple emotion tags in a single clip.
    # Uncomment to run:
    #
    # print("[ Experiment 2 ] Emotion tag showcase")
    # tagged_text = (
    #     "[excited] I have incredible news to share with you! "
    #     "[pause] But first, [clearing throat] let me compose myself. "
    #     "[whisper] Between you and me, this changes everything. "
    #     "[chuckle] I can't believe it actually worked. "
    #     "[sad] Although, it did take longer than expected."
    # )
    # audio = generate(model, tagged_text)
    # save(audio, f"{OUTPUT_DIR}/fish_emotions.wav")

    # ── Experiment 3: Multi-speaker dialogue ─────────────────────────────────
    # Use <|speaker:0|> and <|speaker:1|> to switch between speakers.
    # Uncomment to run:
    #
    # print("[ Experiment 3 ] Multi-speaker dialogue")
    # dialogue = (
    #     "<|speaker:0|> Did you hear that Fish Audio S2 Pro is running locally on a Mac? "
    #     "<|speaker:1|> [excited] No way, that's actually possible? "
    #     "<|speaker:0|> Absolutely. No cloud, no API key, everything on-device. "
    #     "<|speaker:1|> [whisper] That's honestly incredible."
    # )
    # audio = generate(model, dialogue)
    # save(audio, f"{OUTPUT_DIR}/fish_multispeaker.wav")

    # ── Experiment 4: Speed comparison ───────────────────────────────────────
    # Uncomment to run:
    #
    # print("[ Experiment 4 ] Speed comparison")
    # for spd in [0.75, 1.0, 1.25]:
    #     print(f"  speed={spd}x")
    #     audio = generate(model, TEXT, speed=spd)
    #     save(audio, f"{OUTPUT_DIR}/fish_speed_{str(spd).replace('.', '_')}.wav")

    # ── Experiment 5: Voice cloning ───────────────────────────────────────────
    # Provide your own voice recording to clone it into the output.
    # Uncomment and set REF_AUDIO above to try this.
    #
    # print("[ Experiment 5 ] Voice cloning")
    # clone_text = (
    #     "[excited] This is my cloned voice speaking entirely new content. "
    #     "The model uses my reference recording to match my voice character."
    # )
    # audio = generate(model, clone_text, ref_audio=REF_AUDIO, ref_text=REF_TEXT)
    # save(audio, f"{OUTPUT_DIR}/fish_voice_clone.wav")
