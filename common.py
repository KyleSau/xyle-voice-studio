"""Paths and helpers shared by the voice scripts."""
import contextlib
import io
import os
import sys
import types
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRETRAINED = ROOT / "pretrained"
BASE_MODELS = {
    "1.7B": PRETRAINED / "Qwen3-TTS-12Hz-1.7B-Base",
    "0.6B": PRETRAINED / "Qwen3-TTS-12Hz-0.6B-Base",
}
WHISPER = PRETRAINED / "whisper-large-v3-turbo"
# Recordings, training runs and voices live here; VOICE_WORKSPACE moves them elsewhere.
WORKSPACE = Path(os.environ.get("VOICE_WORKSPACE", ROOT))
DATASET = WORKSPACE / "dataset"
VOICES = WORKSPACE / "voices"
TRAINING = WORKSPACE / "training"
OUTPUTS = WORKSPACE / "outputs"
SR = 24000

# Fine-tuned voices are trained with the language tag left out ("Auto"); passing an
# explicit language at inference shifts the prompt layout away from what they learned.
FINETUNED_LANGUAGE = "Auto"


def import_qwen_tts():
    """Import qwen_tts without the noise from its unused 25 Hz tokenizer
    (a 'SoX not found' error and a flash-attn banner)."""
    sys.modules.setdefault("sox", types.ModuleType("sox"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    with contextlib.redirect_stdout(io.StringIO()):
        import qwen_tts
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    return qwen_tts


GB = 2**30


@contextlib.contextmanager
def low_memory_load(headroom_gb: float = 0.75):
    """Stream model files through a small slice of RAM.

    Weights are memory-mapped while loading, and Windows normally keeps every page of a
    multi-GB file resident, pushing other apps out to the page file to make room. A hard
    cap on this process's working set makes it recycle its own pages instead; dropped
    file pages are clean, so discarding them costs nothing."""
    if os.name != "nt":
        yield
        return
    import ctypes
    from ctypes import wintypes
    import psutil
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetProcessWorkingSetSizeEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                               ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(wintypes.DWORD)]
    k32.SetProcessWorkingSetSizeEx.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t, wintypes.DWORD]
    HARD_MAX_ENABLE, HARD_MAX_DISABLE, HARD_MIN_DISABLE = 0x4, 0x8, 0x2
    proc = k32.GetCurrentProcess()
    lo, hi, flags = ctypes.c_size_t(), ctypes.c_size_t(), wintypes.DWORD()
    k32.GetProcessWorkingSetSizeEx(proc, ctypes.byref(lo), ctypes.byref(hi), ctypes.byref(flags))
    cap = psutil.Process().memory_info().rss + int(headroom_gb * GB)
    capped = k32.SetProcessWorkingSetSizeEx(proc, lo.value, cap, HARD_MAX_ENABLE | HARD_MIN_DISABLE)
    try:
        yield
    finally:
        if capped:
            # A soft limit is advisory; it just mustn't sit below the current size, or Windows trims down to it
            k32.SetProcessWorkingSetSizeEx(proc, lo.value, max(hi.value, cap), HARD_MAX_DISABLE | HARD_MIN_DISABLE)


def be_nice():
    """Lower CPU priority and thread count so the rest of the PC stays responsive.
    The heavy lifting happens on the GPU, so this costs little speed."""
    import psutil
    import torch
    try:
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except (psutil.Error, AttributeError):
        pass
    torch.set_num_threads(min(4, os.cpu_count() or 4))


def limit_gpu_memory(margin_gb: float = 1.0) -> tuple[float, float]:
    """Cap this process at the GPU memory that is actually free.

    On Windows, going over makes the driver quietly spill into system RAM, which slows
    the whole PC to a crawl. With the cap, running out raises a clear error instead.
    Returns (GB used by other apps, GB this process may use)."""
    import torch
    free, total = torch.cuda.mem_get_info()
    budget = max(free - margin_gb * GB, 0)
    torch.cuda.set_per_process_memory_fraction(budget / total)
    return (total - free) / GB, budget / GB


def check_free_ram(need_gb: float, purpose: str, pause: bool = True):
    """Warn (and optionally pause, when run by hand) if RAM is too tight for `purpose`."""
    import psutil
    avail = psutil.virtual_memory().available / GB
    if avail >= need_gb:
        return
    usage = {}
    for p in psutil.process_iter(["name", "memory_info"]):
        mem = p.info["memory_info"]
        if mem and p.pid != os.getpid():
            name = (p.info["name"] or "?").removesuffix(".exe")
            usage[name] = usage.get(name, 0) + mem.rss
    skip = {"System", "Idle", "Registry", "Memory Compression", "svchost", "MsMpEng", "dwm", "csrss"}
    top = sorted(((n, b / GB) for n, b in usage.items() if n not in skip), key=lambda x: -x[1])[:6]
    print(f"\nHeads up: only {avail:.1f} GB of RAM is free, and {purpose} wants about {need_gb:.0f} GB.")
    print("If it runs short, Windows pushes other apps out to disk and the whole PC stutters.")
    print("Biggest RAM users right now: " + ", ".join(f"{n} {gb:.1f} GB" for n, gb in top))
    if pause and sys.stdin is not None and sys.stdin.isatty():
        try:
            input("Close what you can (browser tabs, extra windows), then press Enter to continue... ")
        except EOFError:  # no one at the keyboard
            print()
            return
        print(f"Free RAM now: {psutil.virtual_memory().available / GB:.1f} GB\n")


def load_model(path: Path, device: str = "cuda:0"):
    import torch
    qwen_tts = import_qwen_tts()
    torch.zeros(1, device=device)  # start CUDA before capping the working set
    with low_memory_load():
        return qwen_tts.Qwen3TTSModel.from_pretrained(
            str(path), device_map=device, dtype=torch.bfloat16, attn_implementation="sdpa")


def list_voices() -> list[Path]:
    """Fine-tuned voices exported by train.py, newest first."""
    if not VOICES.exists():
        return []
    voices = [d for d in VOICES.iterdir() if (d / "config.json").exists() and (d / "model.safetensors").exists()]
    return sorted(voices, key=lambda d: d.stat().st_mtime, reverse=True)


def voice_speaker(voice_dir: Path) -> str:
    import json
    cfg = json.loads((voice_dir / "config.json").read_text(encoding="utf-8"))
    return next(iter(cfg["talker_config"]["spk_id"]))
