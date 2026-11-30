"""Type anything and hear it in your voice.

    python speak.py                            open the app in your browser
    python speak.py "Hello there!" -o hi.wav   one-off from the command line (newest voice)
    python speak.py "Hello" --voice instant    instant clone from your recordings, no training

Voices come from voices/ (made by train.py). "Instant clone" needs no training: it copies
your voice from one of your recorded takes, so it works after recording a minute or so.
"""
import argparse
import gc
import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import fast
from common import (BASE_MODELS, DATASET, FINETUNED_LANGUAGE, OUTPUTS, check_free_ram, limit_gpu_memory, list_voices,
                    load_model, voice_speaker)
from player import Player, default_output, output_devices

INSTANT = "Instant clone (from my recordings)"
LANGUAGES = ["Auto", "English", "Chinese", "Japanese", "Korean", "German", "French", "Russian", "Portuguese", "Spanish", "Italian"]
CHUNK_CHARS = 250   # longer passages are split at sentence boundaries and generated in batches
BATCH = 4
GAP_S, PARAGRAPH_GAP_S = 0.25, 0.6

_loaded = {"key": None, "tts": None, "speaker": None}
_prompts = {}


# ---------------------------------------------------------------- voices

def voice_choices() -> list[str]:
    return [d.name for d in list_voices()] + [INSTANT]


def reference_takes(limit: int = 15) -> list[dict]:
    """Cleanest 5-15 s takes: the best references for instant cloning."""
    meta = DATASET / "metadata.jsonl"
    if not meta.exists():
        return []
    takes = [json.loads(l) for l in meta.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Free-talk takes are out: their saved text is the topic, not what was said
    takes = [t for t in takes if 5 <= t["duration"] <= 15 and not t.get("free") and (DATASET / t["audio"]).exists()]
    return sorted(takes, key=lambda t: -t.get("snr", 0))[:limit]


def take_label(t: dict) -> str:
    text = t["text"] if len(t["text"]) <= 64 else t["text"][:61] + "..."
    return f"{t.get('emoji', '')} {text}  ({t['duration']:.0f} s)".strip()


def get_model(voice: str):
    key = "instant" if voice == INSTANT else voice
    if _loaded["key"] != key:
        first = _loaded["key"] is None
        _loaded["tts"] = None
        gc.collect()
        torch.cuda.empty_cache()
        if first:
            limit_gpu_memory()
            check_free_ram(2, "the voice app", pause=False)
        path = BASE_MODELS["1.7B"] if voice == INSTANT else next(d for d in list_voices() if d.name == voice)
        print(f"Loading {voice}...")
        _loaded["tts"], _loaded["key"] = fast.speed_up(load_model(path)), key
        _loaded["speaker"] = None if voice == INSTANT else voice_speaker(path)
        # The first pass through each part of the pipeline is slow (GPU kernel setup), so take it now
        takes = reference_takes(1)
        if voice != INSTANT or takes:
            speak_live("Hi.", voice, lambda audio: None, takes[0] if takes else None)
    return _loaded["tts"]


def clone_prompt(tts, take: dict):
    if take["id"] not in _prompts:
        _prompts[take["id"]] = tts.create_voice_clone_prompt(ref_audio=str(DATASET / take["audio"]), ref_text=take["text"])
    return _prompts[take["id"]]


# ---------------------------------------------------------------- text

def split_text(text: str) -> list[tuple[str, bool]]:
    """Split into chunks of whole sentences. Returns (chunk, ends_paragraph) pairs."""
    chunks = []
    for para in [p.strip() for p in re.split(r"\n\s*\n|\r?\n", text) if p.strip()]:
        sentences = re.split(r"(?<=[.!?…。！？])\s+", para)
        current = ""
        for s in sentences:
            if current and len(current) + len(s) + 1 > CHUNK_CHARS:
                chunks.append([current, False])
                current = s
            else:
                current = f"{current} {s}".strip()
        if current:
            chunks.append([current, False])
        chunks[-1][1] = True
    return [tuple(c) for c in chunks]


# ---------------------------------------------------------------- synthesis

def synthesize(text: str, voice: str, take: dict | None = None, language: str = "Auto",
               temperature: float = 0.9, seed: int = -1, progress=None):
    chunks = split_text(text)
    if not chunks:
        raise ValueError("Type something to say first.")
    tts = get_model(voice)
    if seed is not None and seed >= 0:
        torch.manual_seed(seed)
    gen = dict(temperature=temperature, subtalker_temperature=temperature, max_new_tokens=2048)

    pieces, sr = [], 24000
    for i in range(0, len(chunks), BATCH):
        if progress:
            progress(i / len(chunks), desc=f"Generating part {i + 1} of {len(chunks)}")
        batch = chunks[i:i + BATCH]
        texts = [c[0] for c in batch]
        if voice == INSTANT:
            if take is None:
                raise ValueError("Record a few lines in the studio first (1_record.bat).")
            wavs, sr = tts.generate_voice_clone(text=texts, language=[language] * len(texts),
                                                voice_clone_prompt=clone_prompt(tts, take), **gen)
        else:
            wavs, sr = tts.generate_custom_voice(text=texts, speaker=_loaded["speaker"],
                                                 language=[FINETUNED_LANGUAGE] * len(texts), **gen)
        for (_, para_end), wav in zip(batch, wavs):
            pieces += [wav.astype(np.float32), np.zeros(int(sr * (PARAGRAPH_GAP_S if para_end else GAP_S)), np.float32)]
    audio = np.concatenate(pieces[:-1])
    peak = np.abs(audio).max()
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    return audio, sr


def speak_live(text: str, voice: str, on_audio, take: dict | None = None, language: str = "Auto",
               temperature: float = 0.9, seed: int = -1, cancel=None) -> tuple[np.ndarray, int, float]:
    """Generate one sentence at a time and pass each piece of audio to on_audio() as soon as it
    exists. Returns the full audio, its sample rate, and seconds until the first sound.
    cancel: a threading.Event; setting it stops generation within a frame or two."""
    chunks = split_text(text)
    if not chunks:
        raise ValueError("Type something to say first.")
    if voice == INSTANT and take is None:
        raise ValueError("Record a few lines in the studio first (1_record.bat).")
    tts = get_model(voice)
    if seed is not None and seed >= 0:
        torch.manual_seed(seed)
    gen = dict(temperature=temperature, subtalker_temperature=temperature, max_new_tokens=2048)

    t0 = time.perf_counter()
    pieces, first_sound, sr = [], None, fast.SR
    for sentence, para_end in chunks:
        if voice == INSTANT:
            prompt = clone_prompt(tts, take)
            run = lambda: tts.generate_voice_clone(text=sentence, language=language, voice_clone_prompt=prompt, **gen)
            prefix = prompt[0].ref_code
        else:
            run = lambda: tts.generate_custom_voice(text=sentence, speaker=_loaded["speaker"],
                                                    language=FINETUNED_LANGUAGE, **gen)
            prefix = None
        for audio in fast.stream(tts, run, prefix_codes=prefix, cancel=cancel):
            audio = np.clip(audio, -0.99, 0.99)
            if first_sound is None:
                first_sound = time.perf_counter() - t0
            on_audio(audio)
            pieces.append(audio)
        if cancel is not None and cancel.is_set():
            break
        gap = np.zeros(int(sr * (PARAGRAPH_GAP_S if para_end else GAP_S)), np.float32)
        on_audio(gap)
        pieces.append(gap)
    if cancel is not None and cancel.is_set():
        return (np.concatenate(pieces) if pieces else np.zeros(0, np.float32)), sr, first_sound
    return np.concatenate(pieces[:-1]), sr, first_sound


def save_output(audio: np.ndarray, sr: int, voice: str, text: str) -> Path:
    OUTPUTS.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower())[:40].strip("-") or "speech"
    name = "instant" if voice == INSTANT else voice
    path = OUTPUTS / f"{datetime.now():%Y%m%d-%H%M%S}_{name}_{slug}.wav"
    sf.write(path, audio, sr)
    return path


# ---------------------------------------------------------------- app

def run_app(port: int | None):
    import gradio as gr

    takes = reference_takes()
    take_labels = [take_label(t) for t in takes]
    voices = voice_choices()
    player = Player()
    devices = output_devices()
    default_device = default_output()

    def generate(text, voice, take_lbl, language, temperature, seed, live, play_on, progress=gr.Progress()):
        take = takes[take_labels.index(take_lbl)] if take_lbl in take_labels else None
        t0 = time.time()
        try:
            if live:
                if not play_on:
                    raise ValueError("Pick at least one device under 'Play on'.")
                player.use(play_on)
                audio, sr, first = speak_live(text, voice, player.put, take, language, temperature, int(seed))
                timing = f"First sound after {first * 1000:.0f} ms."
            else:
                audio, sr = synthesize(text, voice, take, language, temperature, int(seed), progress)
                timing = f"Took {time.time() - t0:.1f} s."
        except ValueError as e:
            raise gr.Error(str(e))
        path = save_output(audio, sr, voice, text)
        result = gr.Audio(value=(sr, audio), autoplay=not live)  # live mode already played it
        return result, f"{timing} {len(audio) / sr:.1f} s of audio, saved to {path}"

    def generate_and_clear(*args):
        return *generate(*args), ""

    def refresh():
        return gr.Dropdown(choices=voice_choices())

    with gr.Blocks(title="My Voice") as app:
        gr.Markdown("## My Voice\nType anything and press Enter to hear it in your voice.")
        with gr.Row():
            with gr.Column(scale=3):
                text = gr.Textbox(label="Say something", lines=1, max_lines=10, autofocus=True,
                                  placeholder="Type and press Enter...")
                with gr.Row():
                    go = gr.Button("Speak", variant="primary", scale=3)
                    stop = gr.Button("Stop", scale=1)
                audio = gr.Audio(label="Last result", type="numpy", interactive=False)
                info = gr.Markdown()
            with gr.Column(scale=2):
                with gr.Row():
                    voice = gr.Dropdown(voices, value=voices[0], label="Voice", scale=4)
                    gr.Button("↻", scale=0, min_width=40).click(refresh, outputs=voice)
                live = gr.Checkbox(True, label="Play live as it's generated",
                                   info="Starts talking in a fraction of a second. Off: wait for the whole clip.")
                play_on = gr.Dropdown(devices, value=[default_device] if default_device else [], multiselect=True,
                                      label="Play on", info="Add 'CABLE Input' to use the voice as a mic in Discord or games")
                temperature = gr.Slider(0.5, 1.2, value=0.9, step=0.05, label="Expressiveness",
                                        info="Lower is steadier, higher is livelier")
                seed = gr.Number(value=-1, precision=0, label="Seed", info="-1 for random; fix it to repeat a result")
                with gr.Accordion("Instant clone settings", open=voices[0] == INSTANT):
                    take = gr.Dropdown(take_labels, value=take_labels[0] if take_labels else None, label="Reference take",
                                       info="The voice is copied from this recording. Try a few: they all sound a little different.")
                    language = gr.Dropdown(LANGUAGES, value="Auto", label="Language")
                    if not takes:
                        gr.Markdown("No recordings yet. Record at least one line between 5 and 15 seconds long in the studio.")

        inputs = [text, voice, take, language, temperature, seed, live, play_on]
        go.click(generate, inputs, [audio, info])
        text.submit(generate_and_clear, inputs, [audio, info, text])
        stop.click(player.stop)

    app.queue().launch(inbrowser=True, server_port=port, theme=gr.themes.Soft())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="?", help="text to speak; leave out to open the app")
    ap.add_argument("-o", "--out", help="output .wav path (default: outputs/)")
    ap.add_argument("--voice", help="voice name from voices/, or 'instant'")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--play", action="store_true", help="play it live on the default speakers as it's generated")
    ap.add_argument("--port", type=int, help="app port (default: first free one from 7860)")
    args = ap.parse_args()

    if args.text is None:
        run_app(args.port)
        return

    voices = voice_choices()
    voice = INSTANT if args.voice == "instant" or voices == [INSTANT] else (args.voice or voices[0])
    if voice not in voices:
        raise SystemExit(f"Unknown voice '{voice}'. Available: {', '.join(v for v in voices if v != INSTANT)} or 'instant'")
    takes = reference_takes()
    take = takes[0] if takes else None
    if args.play:
        player = Player()
        player.use([default_output()])
        audio, sr, first = speak_live(args.text, voice, player.put, take, temperature=args.temperature, seed=args.seed)
        print(f"First sound after {first * 1000:.0f} ms")
        player.wait()
    else:
        audio, sr = synthesize(args.text, voice, take, temperature=args.temperature, seed=args.seed)
    path = Path(args.out) if args.out else save_output(audio, sr, voice, args.text)
    sf.write(path, audio, sr)
    print(f"Saved {len(audio) / sr:.1f} s to {path}")


if __name__ == "__main__":
    main()
