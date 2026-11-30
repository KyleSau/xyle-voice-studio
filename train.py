"""Train a custom voice on your recordings: the local version of a "professional voice clone".

    python train.py --name myvoice

1. Checks every take against its line with Whisper and skips misreads.
2. Encodes the audio into Qwen3-TTS codec tokens (cached, so re-runs are quick).
3. Fine-tunes the Qwen3-TTS Base model with LoRA, holding out a few clips to score each epoch.
4. Writes a sample clip for every epoch to training/<name>/samples/ and exports the
   best-scoring epoch as a ready-to-use voice in voices/<name>/.

Prefer a different epoch after listening to the samples?

    python train.py --name myvoice --export 4

The training step follows Qwen's finetuning/sft_12hz.py, but aligns inputs and labels with
what the model actually sees at inference time. The official script feeds raw text
embeddings (inference runs them through text_projection), shifts the labels twice (its
labels are pre-shifted and the HF loss shifts again), and conditions the code predictor
on the wrong frame. On real speech the pretrained model scores ~12.5 loss under that
layout versus ~0.7 under this one.
"""
import argparse
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F

from common import (BASE_MODELS, DATASET, FINETUNED_LANGUAGE, ROOT, SR, TRAINING, VOICES, WHISPER, be_nice,
                    check_free_ram, import_qwen_tts, limit_gpu_memory, load_model, low_memory_load)

sys.path.insert(0, str(ROOT / "Qwen3-TTS" / "finetuning"))

SPEAKER_TOKEN = 3000  # codec-embedding row the official recipe uses for a fine-tuned speaker
CODEC_FPS = 12.5
TRAIN_RAM_GB = 3  # measured peak: ~1.7 GB resident, plus room so Windows doesn't page other apps out
LORA_TARGETS = (r"talker\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
                r"|talker\.codec_head|talker\.code_predictor\.lm_head\.\d+"
                r"|talker\.text_projection\.linear_fc[12]|talker\.code_predictor\.small_to_mtp_projection")
SAMPLE_TEXT = ("Hi there! This is my new voice, generated completely on my own computer. "
               "Pretty wild, right? Let me know what you think.")


def log(msg: str = ""):
    print(msg, flush=True)


# ---------------------------------------------------------------- data

def load_clips() -> list[dict]:
    meta = DATASET / "metadata.jsonl"
    if not meta.exists():
        sys.exit("No recordings found. Run 1_record.bat first.")
    clips = [json.loads(l) for l in meta.read_text(encoding="utf-8").splitlines() if l.strip()]
    clips = [c for c in clips if (DATASET / c["audio"]).exists()]
    long = [c for c in clips if c["duration"] > 30]
    if long:
        log(f"Skipping {len(long)} take(s) longer than 30 s.")
    return [c for c in clips if 0.8 <= c["duration"] <= 30]


def clip_key(c: dict) -> str:
    """Changes whenever a line is re-recorded, so cached results are refreshed."""
    return f"{c['text']}|{(DATASET / c['audio']).stat().st_mtime_ns}"


def read_clip(c: dict) -> np.ndarray:
    audio, sr = sf.read(DATASET / c["audio"], dtype="float32")
    assert sr == SR, f"{c['audio']} is {sr} Hz, expected {SR}"
    return audio


NUMBER_WORDS = set("""zero oh one two three four five six seven eight nine ten eleven twelve thirteen fourteen
    fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred
    thousand million billion point first second third fourth fifth sixth seventh eighth ninth tenth eleventh
    twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth thirtieth""".split())


def without_numbers(text: str) -> str:
    """Whisper writes "fourteen sixty-two" as "1462", so numbers are left out of the comparison."""
    return " ".join(w for w in text.split() if w not in NUMBER_WORDS and not any(ch.isdigit() for ch in w))


def check_transcripts(clips: list[dict], max_wer: float, check: bool = True) -> list[dict]:
    """Transcribe takes with Whisper. Scripted takes that don't match their line are dropped
    (if `check`); free-talk takes have no script, so Whisper's transcript becomes their text."""
    import jiwer
    cache_path = DATASET / "checks.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = [c for c in clips if (check or c.get("free")) and cache.get(c["id"], {}).get("key") != clip_key(c)]
    if todo:
        from transformers import pipeline
        log(f"Checking {len(todo)} take(s) with Whisper...")
        torch.zeros(1, device="cuda:0")
        with low_memory_load():
            asr = pipeline("automatic-speech-recognition", model=str(WHISPER), dtype=torch.float16, device="cuda:0")
        normalize = asr.tokenizer.normalize
        audio = [{"raw": soxr.resample(read_clip(c), SR, 16000), "sampling_rate": 16000} for c in todo]
        for c, out in zip(todo, asr(audio, batch_size=8, generate_kwargs={"task": "transcribe"})):
            heard = out["text"].strip()
            # Whisper's normalizer deletes anything in parentheses, so turn them into commas first
            ref, hyp = (without_numbers(normalize(re.sub(r"[()\[\]]", ",", t))) for t in (c["text"], heard))
            wer = jiwer.wer(ref, hyp) if ref else 0.0
            cache[c["id"]] = {"key": clip_key(c), "heard": heard, "wer": round(wer, 3)}
        del asr
        torch.cuda.empty_cache()
        cache_path.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")

    keep = []
    for c in clips:
        if c.get("free"):
            if cache[c["id"]]["heard"]:
                keep.append({**c, "text": cache[c["id"]]["heard"]})
        elif not check or cache[c["id"]]["wer"] <= max_wer:
            keep.append(c)
    bad = [c for c in clips if check and not c.get("free") and cache[c["id"]]["wer"] > max_wer]
    if bad:
        log(f"\nSkipping {len(bad)} take(s) that don't match their line (re-record them in the studio):")
        for c in bad:
            log(f"  expected: {c['text']}\n  heard:    {cache[c['id']]['heard']}\n")
    free = sum(1 for c in keep if c.get("free"))
    if free:
        log(f"Using Whisper's transcripts for {free} free-talk take(s).")
    return keep


def encode_codes(model, clips: list[dict]) -> dict[str, torch.Tensor]:
    cache_path = DATASET / "codes.pt"
    cache = torch.load(cache_path) if cache_path.exists() else {}
    todo = [c for c in clips if c["id"] not in cache or cache[c["id"]][0] != clip_key(c)]
    if todo:
        log(f"Encoding {len(todo)} take(s) into codec tokens...")
        for i in range(0, len(todo), 16):
            batch = todo[i:i + 16]
            enc = model.speech_tokenizer.encode([read_clip(c) for c in batch], sr=SR)
            for c, codes in zip(batch, enc.audio_codes):
                cache[c["id"]] = (clip_key(c), codes.cpu().to(torch.int16))
        torch.save(cache, cache_path)
    return {c["id"]: cache[c["id"]][1] for c in clips}


# Sections in your everyday voice (no emotion, volume or pace instruction); "" = takes recorded without sections
NEUTRAL_STYLES = {"", "Everyday", "Hanging out", "Plans & errands", "Explaining", "Storytelling", "Talking it through",
                  "Telling a story", "Same words: neutral", "Free talk", "Open mic", "Read anything"}


def speaker_embedding(model, clips: list[dict]) -> torch.Tensor:
    """Voice print from ~30 s of clean takes in your normal voice (steadier than any single clip).
    It anchors the voice's default sound, so emotional or shouted takes are only used as a fallback."""
    parts, total = [], 0.0
    for c in sorted(clips, key=lambda c: (c.get("style", "") not in NEUTRAL_STYLES, -c.get("snr", 0))):
        parts += [read_clip(c), np.zeros(SR // 10, dtype=np.float32)]
        total += c["duration"]
        if total >= 30:
            break
    with torch.no_grad():
        return model.extract_speaker_embedding(audio=np.concatenate(parts), sr=SR).detach()


def make_dataset(processor, config):
    from dataset import TTSDataset  # Qwen3-TTS/finetuning/dataset.py

    class VoiceDataset(TTSDataset):
        """The official dataset, fed with pre-encoded codes. The per-clip reference mel is
        unused: every clip is conditioned on the same speaker embedding."""
        def __getitem__(self, idx):
            item = self.data_list[idx]
            text_ids = self._tokenize_texts(self._build_assistant_text(item["text"]))
            return {"text_ids": text_ids[:, :-5], "audio_codes": item["codes"].long(),
                    "ref_mel": torch.zeros(1, 1, 128)}

    return lambda items: VoiceDataset(items, processor, config)


class LengthBatches:
    """Batches of similar-length clips, capped by total audio so a batch of long takes
    can't need much more GPU memory than a batch of short ones."""
    def __init__(self, items: list[dict], max_items: int, max_seconds: float, shuffle: bool):
        max_frames = max_seconds * CODEC_FPS
        self.batches, current = [], []
        for i in sorted(range(len(items)), key=lambda i: len(items[i]["codes"])):
            n = len(items[i]["codes"])  # longest in the batch so far, since sorted
            if current and (len(current) >= max_items or (len(current) + 1) * n > max_frames):
                self.batches.append(current)
                current = []
            current.append(i)
        if current:
            self.batches.append(current)
        self.shuffle = shuffle

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        batches = list(self.batches)
        if self.shuffle:
            random.shuffle(batches)
        return iter(batches)


# ---------------------------------------------------------------- training

def compute_loss(model, batch: dict, spk: torch.Tensor):
    talker = model.talker
    ids, codec_ids, codec_mask = batch["input_ids"], batch["codec_ids"], batch["codec_mask"]

    text = talker.text_projection(talker.model.text_embedding(ids[:, :, 0])) * batch["text_embedding_mask"]
    codec = talker.model.codec_embedding(ids[:, :, 1]) * batch["codec_embedding_mask"]
    codec[:, 6, :] = spk
    embeds = text + codec
    # Each frame's input is the sum of all 16 codebooks of the previous frame, as at inference
    for i in range(1, 16):
        embeds = embeds + talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i]) * codec_mask.unsqueeze(-1)

    out = talker(inputs_embeds=embeds[:, :-1], attention_mask=batch["attention_mask"][:, :-1],
                 output_hidden_states=True, use_cache=False)
    talker_loss = F.cross_entropy(out.logits.float().transpose(1, 2), batch["codec_0_labels"][:, 1:], ignore_index=-100)

    # The code predictor fills in codebooks 1-15 from the hidden state that predicted codebook 0
    hidden = out.hidden_states[0][-1][codec_mask[:, 1:]]
    codes = codec_ids[codec_mask]
    sub_in = [hidden.unsqueeze(1), talker.get_input_embeddings()(codes[:, :1])]
    sub_in += [talker.code_predictor.get_input_embeddings()[i - 1](codes[:, i:i + 1]) for i in range(1, 15)]
    sub_logits = talker.code_predictor.forward_finetune(inputs_embeds=torch.cat(sub_in, dim=1), use_cache=False).logits
    sub_loss = F.cross_entropy(sub_logits.float().transpose(1, 2), codes[:, 1:])
    return talker_loss + 0.3 * sub_loss, talker_loss.item(), sub_loss.item()


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, spk) -> float:
    model.eval()
    losses = []
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _, _ = compute_loss(model, to_device(batch, model.device), spk)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def write_sample(tts, spk: torch.Tensor, path: Path, text: str = SAMPLE_TEXT):
    from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem
    tts.model.eval()
    prompt = [VoiceClonePromptItem(ref_code=None, ref_spk_embedding=spk, x_vector_only_mode=True, icl_mode=False, ref_text=None)]
    torch.manual_seed(0)
    wavs, sr = tts.generate_voice_clone(text=text, language=FINETUNED_LANGUAGE, voice_clone_prompt=prompt,
                                        non_streaming_mode=True, max_new_tokens=1024)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wavs[0], sr)
    tts.model.train()


# ---------------------------------------------------------------- export

def lora_state(model) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}


SAFETENSORS_DTYPES = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.float64: "F64",
                      torch.int64: "I64", torch.int32: "I32", torch.int16: "I16", torch.int8: "I8",
                      torch.uint8: "U8", torch.bool: "BOOL"}


def merged_tensors(model, spk: torch.Tensor) -> list[tuple]:
    """(name, reference tensor, make) for each weight of the exported voice: base weights with
    the LoRA updates folded in, under the original names. `make` builds the tensor on demand."""
    from peft.tuners.lora import LoraLayer
    lora = {name + ".weight": m for name, m in model.named_modules() if isinstance(m, LoraLayer)}

    def merged(v, m):
        return (v.float() + m.get_delta_weight("default").float()).to(v.dtype)

    def with_speaker(v):
        w = v.clone()
        w[SPEAKER_TOKEN] = spk.to(w.dtype)
        return w

    entries = []
    for k, v in model.state_dict().items():
        if "lora_" in k or k.startswith("speaker_encoder."):
            continue
        name = k.replace(".base_layer.", ".")
        if name in lora:
            entries.append((name, v, lambda v=v, m=lora[name]: merged(v, m)))
        elif name == "talker.model.codec_embedding.weight":
            entries.append((name, v, lambda v=v: with_speaker(v)))
        else:
            entries.append((name, v, lambda v=v: v))
    return entries


def save_streaming(path: Path, entries: list[tuple]):
    """Write a .safetensors file one tensor at a time. safetensors' own save_file builds the
    whole file in memory first, which for this model is ~8 GB of RAM."""
    header, offset = {}, 0
    for name, ref, _ in entries:
        size = ref.numel() * ref.element_size()
        header[name] = {"dtype": SAFETENSORS_DTYPES[ref.dtype], "shape": list(ref.shape), "data_offsets": [offset, offset + size]}
        offset += size
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    unflushed = 0
    with torch.no_grad(), open(path, "wb") as f:
        f.write(len(raw).to_bytes(8, "little"))
        f.write(raw)
        for _, ref, make in entries:
            f.write(make().detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy())
            # Windows otherwise holds GBs of unwritten file data in RAM and lets it pile up
            unflushed += ref.numel() * ref.element_size()
            if unflushed > 256 * 2**20:
                f.flush()
                os.fsync(f.fileno())
                unflushed = 0


def export_voice(model, spk: torch.Tensor, base_dir: Path, out_dir: Path, speaker: str):
    def link_or_copy(src, dst):
        try:
            os.link(src, dst)  # unchanged files (the 650 MB speech tokenizer) cost no extra disk or RAM
        except OSError:
            shutil.copy2(src, dst)

    def replaced_files(folder, names):
        # Only the top-level weights and config are rewritten; speech_tokenizer/ has its own and keeps them
        top = Path(folder).resolve() == base_dir.resolve()
        return {n for n in names if n == ".cache" or (top and n in ("model.safetensors", "config.json", "README.md"))}

    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(base_dir, out_dir, copy_function=link_or_copy, ignore=replaced_files)
    cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    cfg["tts_model_type"] = "custom_voice"
    cfg["talker_config"]["spk_id"] = {speaker: SPEAKER_TOKEN}
    cfg["talker_config"]["spk_is_dialect"] = {speaker: False}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    save_streaming(out_dir / "model.safetensors", merged_tensors(model, spk.detach()))


def attach_lora(model, rank: int):
    from peft import LoraConfig, get_peft_model
    config = LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.05, target_modules=LORA_TARGETS)
    get_peft_model(model, config)  # injects adapters into `model` in place and freezes everything else
    # Recompute activations in the backward pass instead of storing them: without this,
    # even 4 x 10 s clips need more than the ~10 GB a 12 GB card has free
    model.talker.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="name for the voice, e.g. your first name")
    ap.add_argument("--model", choices=list(BASE_MODELS), default="1.7B", help="base model size (default 1.7B)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32, help="LoRA rank: higher learns more detail, overfits sooner")
    ap.add_argument("--batch-size", type=int, default=4, help="most takes per batch")
    ap.add_argument("--max-batch-seconds", type=float, default=60,
                    help="most audio per batch; lower it if training runs out of GPU memory")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-wer", type=float, default=0.3, help="skip takes whose Whisper transcript differs more than this")
    ap.add_argument("--no-check", action="store_true", help="skip the Whisper transcript check")
    ap.add_argument("--export", type=int, metavar="EPOCH", help="only export a voice from an already-trained epoch")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    speaker = re.sub(r"[^a-z0-9_-]", "", args.name.lower()) or "myvoice"
    run_dir = TRAINING / speaker
    base_dir = BASE_MODELS[args.model]
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    import_qwen_tts()
    be_nice()
    check_free_ram(TRAIN_RAM_GB, "training")
    others_gb, budget_gb = limit_gpu_memory()
    log(f"GPU memory: {others_gb:.1f} GB already used by other apps, so training will use at most {budget_gb:.1f} GB.")
    if budget_gb < 6.5:
        log("That's tight. If training runs out of GPU memory, close games and other GPU-heavy apps, "
            "or add --max-batch-seconds 30.")

    if args.export is not None:
        run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        tts = load_model(BASE_MODELS[run["model"]])
        model = attach_lora(tts.model, run["rank"])
        adapter = torch.load(run_dir / f"epoch-{args.export}.pt")
        model.load_state_dict(adapter, strict=False)
        spk = torch.load(run_dir / "speaker.pt").to(model.device, model.dtype)
        out_dir = VOICES / speaker
        log(f"Exporting epoch {args.export} to {out_dir} ...")
        export_voice(model, spk, BASE_MODELS[run["model"]], out_dir, speaker)
        shutil.copy(run_dir / "samples" / f"epoch-{args.export}.wav", out_dir / "sample.wav")
        log("Done. Pick it in 3_speak.bat.")
        return

    clips = check_transcripts(load_clips(), args.max_wer, check=not args.no_check)
    minutes = sum(c["duration"] for c in clips) / 60
    log(f"\nTraining on {len(clips)} takes ({minutes:.1f} min of audio).")
    if len(clips) < 10:
        sys.exit("Need at least 10 good takes to train. Record some more first.")
    if minutes < 10:
        log("Tip: results improve a lot with 20-30+ minutes of recordings.")

    log(f"Loading Qwen3-TTS {args.model} Base...")
    tts = load_model(base_dir)
    model = tts.model
    codes = encode_codes(model, clips)
    spk = speaker_embedding(model, clips)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(spk.cpu(), run_dir / "speaker.pt")

    items = [{"text": c["text"], "codes": codes[c["id"]]} for c in clips]
    random.shuffle(items)
    n_val = min(max(len(items) // 20, 3), 15)
    val_items, train_items = items[:n_val], items[n_val:]
    make = make_dataset(tts.processor, model.config)
    train_set, val_set = make(train_items), make(val_items)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_sampler=LengthBatches(train_items, args.batch_size, args.max_batch_seconds, shuffle=True),
        collate_fn=train_set.collate_fn)
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_sampler=LengthBatches(val_items, args.batch_size, args.max_batch_seconds, shuffle=False),
        collate_fn=val_set.collate_fn)

    model = attach_lora(model, args.rank)
    params = [p for p in model.parameters() if p.requires_grad]
    log(f"LoRA rank {args.rank}: training {sum(p.numel() for p in params) / 1e6:.1f}M of "
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters.")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, total_steps // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup) *
                                                  (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps)))))
    json.dump({"model": args.model, "rank": args.rank, "clips": len(clips), "minutes": round(minutes, 1)},
              open(run_dir / "run.json", "w"))

    (run_dir / "samples").mkdir(exist_ok=True)
    write_sample(tts, spk, run_dir / "samples" / "epoch-0.wav")
    best = (evaluate(model, val_loader, spk), 0)
    log(f"Before training: held-out loss {best[0]:.3f}   (sample: training/{speaker}/samples/epoch-0.wav)\n")

    model.train()
    t0 = time.time()
    try:
        best = train_epochs(args, tts, model, spk, params, optimizer, scheduler, train_loader, val_loader,
                            total_steps, run_dir, speaker, best, t0)
    except torch.OutOfMemoryError:
        sys.exit(f"\nRan out of free GPU memory (this run could use {budget_gb:.1f} GB). Close games or other "
                 "GPU-heavy apps, or add --max-batch-seconds 30, then run it again.")

    if best[1] == 0:
        log("\nTraining never beat the untrained model on held-out clips. Try more data or a lower --lr.")
        best = (best[0], args.epochs)
    log(f"\nExporting epoch {best[1]} to voices/{speaker} ...")
    model.load_state_dict(torch.load(run_dir / f"epoch-{best[1]}.pt"), strict=False)
    export_voice(model, spk, base_dir, VOICES / speaker, speaker)
    shutil.copy(run_dir / "samples" / f"epoch-{best[1]}.wav", VOICES / speaker / "sample.wav")
    log(f"Done in {(time.time() - t0) / 60:.0f} min. Pick '{speaker}' in 3_speak.bat.")
    log(f"Prefer another epoch? Listen in training/{speaker}/samples, then run: "
        f"python train.py --name {speaker} --export N")


def train_epochs(args, tts, model, spk, params, optimizer, scheduler, train_loader, val_loader,
                 total_steps, run_dir, speaker, best, t0):
    step = 0
    for epoch in range(1, args.epochs + 1):
        running = []
        for i, batch in enumerate(train_loader):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, tl, sl = compute_loss(model, to_device(batch, model.device), spk)
            (loss / args.grad_accum).backward()
            running.append((tl, sl))
            if (i + 1) % args.grad_accum == 0 or i + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    eta = (time.time() - t0) / step * (total_steps - step)
                    tl_avg, sl_avg = np.mean(running[-20:], axis=0)
                    log(f"  epoch {epoch}  step {step}/{total_steps}  loss {tl_avg:.3f} / {sl_avg:.3f}  "
                        f"vram {torch.cuda.max_memory_allocated() / 1e9:.1f} GB  eta {eta / 60:.0f} min")

        val = evaluate(model, val_loader, spk)
        torch.save(lora_state(model), run_dir / f"epoch-{epoch}.pt")
        write_sample(tts, spk, run_dir / "samples" / f"epoch-{epoch}.wav")
        mark = ""
        if val < best[0]:
            best, mark = (val, epoch), "  <- best so far"
        log(f"Epoch {epoch}: held-out loss {val:.3f}{mark}   (sample: training/{speaker}/samples/epoch-{epoch}.wav)")
    return best


if __name__ == "__main__":
    main()
