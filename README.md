# Xyle Voice Studio

Clone your own voice on your own PC. You read lines into a recording page in your browser for
about half an hour, your graphics card trains a voice on those takes, and then anything you type
is spoken in your voice. Nothing leaves your computer.

It is three small programs:

| Step | Launcher | What it does |
|---|---|---|
| 1. Record | `1_record.bat` | A recording page that walks you through lines to read and checks each take |
| 2. Train | `2_train.bat` | Fine-tunes [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) on your takes and saves the result as a voice |
| 3. Speak | `3_speak.bat` | An app where you type text and hear it in your voice (also works from the command line) |

Only clone a voice you have the right to use: your own, or someone's who has clearly said yes.

## What you need

- **Windows 10 or 11.** This was built and used on Windows 11. The Python scripts avoid
  Windows-only calls where they can, but Linux and macOS have not been tried and the launchers
  are `.bat` files.
- **An NVIDIA graphics card with 12 GB of memory.** Built and run on an RTX 4070 Ti (12 GB).
  Training checks how much graphics memory is free and warns when it is under 6.5 GB.
- **About 20 GB of free disk space**: 6 GB of models to download, a few GB for Python packages,
  and about 4 GB for each voice you train.
- **[Python 3.12](https://www.python.org/downloads/)** and **[Git](https://git-scm.com/downloads)**.
- **A microphone.** Any decent one works. Use the same microphone, at the same distance, for
  every take.

## Setup

Open PowerShell where you want the folder to live and run these one at a time.

**1. Get this project and make a Python environment inside it.**

```powershell
git clone https://github.com/KyleSau/xyle-voice-studio.git
cd xyle-voice-studio
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
```

**2. Install PyTorch built for NVIDIA cards.** (The plain `pip install torch` gives you a version
that cannot use the graphics card.)

```powershell
.venv\Scripts\python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

**3. Get Qwen3-TTS.** Training uses files from its `finetuning` folder, so it has to sit inside
this folder under exactly this name. The checkout pins it to the version this was built against.

```powershell
git clone https://github.com/QwenLM/Qwen3-TTS.git
git -C Qwen3-TTS checkout 022e286
.venv\Scripts\python -m pip install ./Qwen3-TTS
```

**4. Install the rest.**

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

**5. Download the models** (about 6 GB) into a `pretrained` folder.

```powershell
.venv\Scripts\huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-Base --local-dir pretrained/Qwen3-TTS-12Hz-1.7B-Base
.venv\Scripts\huggingface-cli download openai/whisper-large-v3-turbo --local-dir pretrained/whisper-large-v3-turbo
```

Whisper is the speech-to-text model that checks your takes. If your card is short on memory you
can also get the smaller voice model (2.4 GB) and train with `--model 0.6B`:

```powershell
.venv\Scripts\huggingface-cli download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir pretrained/Qwen3-TTS-12Hz-0.6B-Base
```

**6. Check it.** This should print `True` and the name of your card:

```powershell
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

When you are done the folder looks like this:

```
xyle-voice-studio\
  .venv\            Python and its packages
  Qwen3-TTS\        the clone from step 3
  pretrained\       the models from step 5
  prompts\          the lines you will read
  recorder\         the recording page
  1_record.bat  2_train.bat  3_speak.bat
  train.py  speak.py  fast.py  player.py  common.py
```

## 1. Record

Double-click `1_record.bat`. A console window opens and the recording page comes up in your
browser at <http://localhost:8765>. Keep the console window open while you record.

The page takes you through the files in `prompts\` in order: everyday talk, casual talk,
emotions, the same sentences said in different moods, pace and volume, tech words and numbers,
longer passages, and a few "free talk" topics where you speak in your own words. Each section
says how to read it.

- **Hold the Space bar while you read a line, and let go when you finish.**
- **Aim for 20 to 30 minutes of audio or more.** Training works with less, but the result
  improves a lot up to there. You do not have to do it in one sitting: takes are saved as you go
  and the page shows which lines you have already done.
- Record in a quiet room and read the way you actually talk.
- Each take is trimmed, set to an even loudness, and checked. The page tells you if a take was
  too loud for the microphone, very quiet, or recorded with a lot of background noise. A take
  longer than 30 seconds is skipped by training, so say those a little quicker.
- Takes are saved to `dataset\wavs\`, and what each one says is written to
  `dataset\metadata.jsonl`.

You can add your own lines: put a `.txt` file in `prompts\`, one line per take. A line starting
with `##` begins a new section (`## emoji | Name | How to read it`). Add `| free` at the end of a
section line for topics to talk about rather than lines to read.

## 2. Train

Close games and anything else that uses the graphics card, then double-click `2_train.bat` and
type a name for the voice (for example your first name). Or, from PowerShell:

```powershell
.venv\Scripts\python train.py --name myvoice
```

What it does:

1. Listens to every take with Whisper and skips the ones where what you said does not match the
   line (free-talk takes are transcribed instead).
2. Turns the audio into the sound tokens the model works with. This is saved, so a second run
   is quick.
3. Trains for 8 rounds ("epochs"), holding back a few takes to score each round.
4. Saves a sample clip from every round to `training\<name>\samples\`, and saves the
   best-scoring round as a finished voice in `voices\<name>\`.

It prints how long it expects to take as it goes. The length depends on how much you recorded.

Listen to the samples. If you like a different round better than the one it picked:

```powershell
.venv\Scripts\python train.py --name myvoice --export 4
```

Useful options (`train.py --help` lists them all):

| Option | |
|---|---|
| `--model 0.6B` | the smaller model: needs less graphics memory |
| `--max-batch-seconds 30` | use this if training stops with "ran out of free GPU memory" |
| `--epochs 8` | how many rounds |
| `--no-check` | skip the Whisper check of your takes |

## 3. Speak

Double-click `3_speak.bat`. An app opens in your browser: pick your voice, type something, and
it is spoken in your voice. Clips are saved to `outputs\`.

From PowerShell:

```powershell
.venv\Scripts\python speak.py "Hello there!" -o hello.wav     # saves a file, using your newest voice
.venv\Scripts\python speak.py "Hello there!" --play           # plays it on your speakers as it is made
.venv\Scripts\python speak.py "Hello" --voice instant         # no training needed, see below
```

**Instant clone.** `--voice instant` (or "Instant clone" in the app) copies your voice from one
of your recorded takes without any training. It works after about a minute of recording, so it
is a quick way to hear something before you commit to a full session. Training is what makes
it sound like you.

## Where your things are kept

| Folder | What is in it |
|---|---|
| `dataset\` | your recordings |
| `training\` | training runs and their sample clips |
| `voices\` | your finished voices, about 4 GB each |
| `outputs\` | clips made by the speak app |

All four are listed in `.gitignore`, so your voice and your recordings are never added to Git.
To keep them on another drive, set the environment variable `VOICE_WORKSPACE` to a folder there
before starting the launchers.

## If something goes wrong

- **"Ran out of free GPU memory" while training.** Close browsers, games and other apps that use
  the card, then run it again with `--max-batch-seconds 30`. If it still does not fit, use
  `--model 0.6B`.
- **`torch.cuda.is_available()` prints `False`.** The CPU-only PyTorch got installed. Run step 2
  of the setup again.
- **A warning that SoX could not be found.** It comes from a part of Qwen3-TTS this project does
  not use. Ignore it.
- **The recording page is not at port 8765.** If something else is using that port, the studio
  takes the next free one and prints the address in its console window.
- **The microphone does not work on the page.** Allow microphone access for `localhost` in your
  browser, and check that Windows has the right microphone set as the default input.

## Credits

- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) by Alibaba's Qwen team (Apache 2.0) is the
  voice model. The training step here follows its `finetuning/sft_12hz.py`, with the inputs and
  labels lined up to match what the model sees when it speaks; the notes at the top of `train.py`
  say what was changed and why.
- [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) by OpenAI checks
  and transcribes the takes.

The models have their own licenses; read them on their pages before using a voice for anything
beyond yourself.
