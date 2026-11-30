"""Local recording studio for building a voice dataset.

Serves a web page that walks through the lines in prompts/*.txt (files in name order).
A line starting with "##" starts a section:

    ## 😤 | Frustrated | Annoyed, but talking, not yelling
    ## 🎙️ | Free talk | Don't read: just talk about the topic | free

and every line below it is recorded in that style. In a "free" section the lines are
topics to talk about; training transcribes those takes with Whisper.

A "sing" section is for the singing model (xyle-sing), not the speaking voice:

    ## 🎹 | Scales | Tap Guide, then sing the notes | sing
    Sing "la" up and down {C3 D3 E3 D3 C3}

Its takes go to dataset_singing/ instead, so they never reach speech training. Notes in
{braces} come off the line and drive the page's Guide button, which plays them first.

Each take is trimmed, loudness-normalized, resampled to 24 kHz mono and written to
dataset/wavs, with its text and style recorded in dataset/metadata.jsonl.

    python recorder/server.py      (then open http://localhost:8765)
"""
import hashlib
import io
import json
import re
import socket
import sys
import threading
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import DATASET, ROOT, SR  # noqa: E402

PAGE = Path(__file__).resolve().parent / "index.html"
PROMPTS_DIR = ROOT / "prompts"
PROMPTS_FILE = ROOT / "prompts.txt"  # older single-file layout, used if prompts/ doesn't exist
SINGING = DATASET.parent / "dataset_singing"  # takes from "sing" sections, for the singing model
NOTES = re.compile(r"\s*\{([^}]*)\}")


def wavs_of(store: Path) -> Path:
    return store / "wavs"


def full_of(store: Path) -> Path:
    return store / "wavs" / "full"  # whole long takes, kept for playback


def meta_of(store: Path) -> Path:
    return store / "metadata.jsonl"

PORT = 8765
TARGET_RMS_DB = -20.0
PEAK_LIMIT = 0.89   # -1 dBFS

lock = threading.Lock()


def prompt_id(text: str, style: str = "") -> str:
    # The style is part of the id, so the same sentence can be recorded in several emotions
    key = f"{style}|{text}" if style else text
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]


def parse_section(header: str, index: int) -> dict:
    parts = [p.strip() for p in header.lstrip("#").split("|")]
    parts += [""] * (4 - len(parts))
    flags = parts[3].lower().replace(",", " ").split()
    return {"index": index, "emoji": parts[0], "label": parts[1], "direction": parts[2],
            "free": "free" in flags, "sing": "sing" in flags}


def store_of(section: dict) -> Path:
    return SINGING if section["sing"] else DATASET


def load_prompts() -> tuple[list[dict], list[dict]]:
    files = sorted(PROMPTS_DIR.glob("*.txt")) if PROMPTS_DIR.is_dir() else [PROMPTS_FILE]
    prompts, sections, seen = [], [], set()
    for file in files:
        section = None
        for line in file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("##"):
                section = parse_section(line, len(sections))
                sections.append(section)
                continue
            if not line or line.startswith("#"):
                continue
            if section is None:  # lines before any header
                section = parse_section(f"## 📝 | {file.stem} |", len(sections))
                sections.append(section)
            pid = prompt_id(line, section["label"])
            if pid not in seen:
                seen.add(pid)
                notes = NOTES.search(line)
                prompts.append({"id": pid, "text": NOTES.sub("", line).strip(), "section": section["index"],
                                "notes": notes.group(1).split() if notes else []})
    return prompts, sections


def load_meta(store: Path = DATASET) -> dict[str, dict]:
    meta = meta_of(store)
    if not meta.exists():
        return {}
    entries = {}
    for line in meta.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            entries[e["id"]] = e
    return entries


def save_meta(entries: dict[str, dict], store: Path = DATASET) -> None:
    tmp = meta_of(store).with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries.values()), encoding="utf-8")
    tmp.replace(meta_of(store))


def frame_db(audio: np.ndarray, frame: int) -> np.ndarray:
    n = len(audio) // frame
    rms = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms)


def speech_span(mask: np.ndarray, min_run: int = 4) -> tuple[int, int] | None:
    """First and last frame of sustained sound. Runs shorter than min_run frames
    (key clicks, mouth pops) are ignored when they sit at the edges."""
    runs, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i >= min_run:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return (runs[0][0], runs[-1][1]) if runs else None


def split_at_pauses(audio: np.ndarray, target: float = 12.0, longest: float = 20.0) -> list[np.ndarray]:
    """Cut a long take at natural pauses into pieces of about `target` seconds, none longer
    than `longest` (training skips clips over 30 s). Cuts land mid-pause, so every piece
    keeps a little silence at both ends."""
    frame, fps = SR // 50, 50
    db = frame_db(audio, frame)
    quiet = db < max(np.percentile(db, 10) + 6, np.percentile(db, 98) - 35)
    pauses, i = [], 0  # (middle frame, length in frames) of every pause of 200 ms or more
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if j - i >= 10:
                pauses.append(((i + j) // 2, j - i))
            i = j
        else:
            i += 1
    cuts, start = [], 0
    while len(db) - start > longest * fps:
        options = [p for p in pauses if start + 3 * fps <= p[0] <= start + longest * fps]
        if options:  # near the target length, favoring longer pauses
            cut = min(options, key=lambda p: abs(p[0] - start - target * fps) - 4 * p[1])[0]
        else:  # no pause at all: cut at the quietest moment
            lo = start + int(target * fps)
            cut = lo + int(np.argmin(db[lo:start + int(longest * fps)]))
        cuts.append(cut)
        start = cut
    if cuts and len(db) - cuts[-1] < 2 * fps:  # don't leave a tiny last piece
        cuts.pop()
    bounds = [0, *(c * frame for c in cuts), len(audio)]
    return [audio[a:b] for a, b in zip(bounds, bounds[1:])]


def process_take(raw: bytes, sing: bool = False) -> tuple[np.ndarray, dict]:
    """Clean up one take. Returns the processed 24 kHz audio and a quality report.
    sing: a held note can be sound nearly all the way through, so the room's noise floor
    is judged from the quietest 3% of the take instead of the quietest 10%."""
    audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SR:
        audio = soxr.resample(audio, sr, SR).astype(np.float32)

    frame = SR // 50  # 20 ms
    if len(audio) < frame * 10:
        raise ValueError("Recording is too short. Hold Space for the whole line.")

    db = frame_db(audio, frame)
    noise_db = float(np.percentile(db, 3 if sing else 10))
    loud_db = float(np.percentile(db, 98))
    mask = db > max(loud_db - 35, noise_db + 8)
    span = speech_span(mask)
    if span is None:
        raise ValueError("Didn't hear any speech. Check the microphone selection.")

    # Keep a little natural room tone around the speech
    start = max(0, span[0] * frame - int(0.15 * SR))
    end = min(len(audio), span[1] * frame + int(0.25 * SR))
    audio = audio[start:end]
    clipped = float(np.abs(audio).max()) >= 0.98  # judged on the kept speech, not trimmed-off key clicks

    speech_db = float(np.mean(db[span[0]:span[1]][mask[span[0]:span[1]]]))
    gain = 10 ** ((TARGET_RMS_DB - speech_db) / 20)
    peak = float(np.abs(audio).max())
    gain = min(gain, PEAK_LIMIT / max(peak, 1e-6))
    audio = (audio * gain).astype(np.float32)

    duration = len(audio) / SR
    snr = loud_db - noise_db
    warnings = []
    if clipped:
        warnings.append("Clipping detected: you were too loud for the mic. Back off a little or lower the input gain.")
    if loud_db < -45:
        warnings.append("Very quiet recording. Move closer to the mic or raise its input level.")
    if snr < 25:
        warnings.append(f"Background noise is high (signal-to-noise {snr:.0f} dB). A quieter room will sound much better.")
    return audio, {"duration": round(duration, 2), "snr": round(snr, 1), "warnings": warnings}


def take_of(entry: dict) -> str:
    """The line a metadata entry belongs to (long free-talk takes are saved as several pieces)."""
    return entry.get("prompt", entry["id"])


def remove_take(meta: dict[str, dict], pid: str, store: Path = DATASET) -> None:
    for key in [k for k, e in meta.items() if take_of(e) == pid]:
        (store / meta.pop(key)["audio"]).unlink(missing_ok=True)
    (wavs_of(store) / f"{pid}.wav").unlink(missing_ok=True)
    (full_of(store) / f"{pid}.wav").unlink(missing_ok=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, body: bytes, content_type: str):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def query_id(self) -> str:
        return parse_qs(urlparse(self.path).query).get("id", [""])[0]

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self.send_bytes(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/state":
            with lock:
                meta = load_meta()
                sung = load_meta(SINGING)
            prompts, sections = load_prompts()
            durations = Counter()
            for e in (*meta.values(), *sung.values()):
                durations[take_of(e)] += e["duration"]
            for s in sections:
                s["total"] = s["recorded"] = 0
            for p in prompts:
                p["duration"] = round(durations[p["id"]], 2) if p["id"] in durations else None
                sections[p["section"]]["total"] += 1
                sections[p["section"]]["recorded"] += p["id"] in durations
            mics = Counter(mic for mic in {take_of(e): e.get("mic") for e in meta.values()}.values() if mic)
            main_mic = {"label": mics.most_common(1)[0][0], "takes": mics.most_common(1)[0][1]} if mics else None
            total = sum(e["duration"] for e in meta.values())
            self.send_json({"prompts": prompts, "sections": sections, "total_seconds": total,
                            "sing_seconds": sum(e["duration"] for e in sung.values()),
                            "clips": len({take_of(e) for e in meta.values()}), "main_mic": main_mic})
        elif path == "/api/audio":
            pid = self.query_id()
            for store in (DATASET, SINGING):
                for wav in (full_of(store) / f"{pid}.wav", wavs_of(store) / f"{pid}.wav"):
                    if wav.exists():
                        self.send_bytes(wav.read_bytes(), "audio/wav")
                        return
            self.send_json({"error": "not found"}, 404)
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        pid = self.query_id()
        prompts, sections = load_prompts()
        prompt = next((p for p in prompts if p["id"] == pid), None)
        if prompt is None:
            self.send_json({"error": "Unknown line. Were the prompt files edited? Reload the page."}, 400)
            return
        section = sections[prompt["section"]]
        store = store_of(section)
        wavs, full = wavs_of(store), full_of(store)

        if path == "/api/save":
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            try:
                audio, report = process_take(raw, sing=section["sing"])
            except ValueError as e:
                self.send_json({"error": str(e)}, 400)
                return
            long_ok = section["free"] or section["sing"]
            if report["duration"] > 30 and not long_ok:
                report["warnings"].append("Longer than 30 seconds, so training will skip it. Try it a bit quicker.")
            # Long free talk and singing are cut at pauses into training-sized pieces
            pieces = split_at_pauses(audio) if long_ok and report["duration"] > 22 else [audio]
            info = {"text": prompt["text"], "snr": report["snr"], "style": section["label"], "emoji": section["emoji"],
                    "free": section["free"], "mic": unquote(self.headers.get("X-Mic", ""))}
            if prompt["notes"]:
                info["notes"] = prompt["notes"]
            with lock:
                wavs.mkdir(parents=True, exist_ok=True)
                meta = load_meta(store)
                remove_take(meta, pid, store)
                if len(pieces) == 1:
                    sf.write(wavs / f"{pid}.wav", audio, SR, subtype="PCM_16")
                    meta[pid] = {"id": pid, "audio": f"wavs/{pid}.wav", "duration": report["duration"], **info}
                else:
                    full.mkdir(parents=True, exist_ok=True)
                    sf.write(full / f"{pid}.wav", audio, SR, subtype="PCM_16")  # for playback only
                    for k, piece in enumerate(pieces, 1):
                        key = f"{pid}-{k}"
                        sf.write(wavs / f"{key}.wav", piece, SR, subtype="PCM_16")
                        meta[key] = {"id": key, "prompt": pid, "audio": f"wavs/{key}.wav",
                                     "duration": round(len(piece) / SR, 2), **info}
                save_meta(meta, store)
            self.send_json({**report, "pieces": len(pieces)})
        elif path == "/api/delete":
            with lock:
                meta = load_meta(store)
                remove_take(meta, pid, store)
                save_meta(meta, store)
            self.send_json({"ok": True})
        else:
            self.send_json({"error": "not found"}, 404)


class StudioServer(ThreadingHTTPServer):
    # Python's default SO_REUSEADDR lets Windows bind a port another program is already
    # listening on, after which requests reach either one. Claim the port exclusively instead.
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def start_server() -> tuple[StudioServer, int]:
    for port in range(PORT, PORT + 20):
        try:
            return StudioServer(("127.0.0.1", port), Handler), port
        except OSError:
            continue  # taken by another program
    sys.exit(f"No free port between {PORT} and {PORT + 19}. Close something and try again.")


def main():
    DATASET.mkdir(parents=True, exist_ok=True)
    server, port = start_server()
    url = f"http://localhost:{port}"
    print(f"Recording studio running at {url}  (Ctrl+C to stop)")
    print(f"Saving takes to {wavs_of(DATASET)} (singing: {wavs_of(SINGING)})")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
