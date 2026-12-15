# shitGPT

A tiny GPT trained on a wonderful dataset. Coherence is optional.

> **BREAKING NEWS:** 23 YEAR OLD MAN SNEEZED IN NEW YORK, SPECULATIONS ARISE THAT IT MAY BE POLLEN. НУ ЧТО❓ ЮНЫЙ 🛩ГЕНИЙ🧠, Я ЖДУ🕘 ОБЪЯСНЕНИЙ😠

- **Model:** GPT-2-style transformer, 10.8M parameters, 6 layers, width 384, 256-byte context.
- **Tokens:** raw UTF-8 bytes (vocab 256 + `<|endoftext|>`), so emoji and Cyrillic just work.
- **Runs in:** a Qt desktop app backed by a dependency-free C engine, or Ollama.

## Download

Windows and macOS builds are on the [Releases page](https://github.com/1stwbsm/shitGPT/releases/latest):

- **shitGPT Portable**: the model is built into the program. Unzip, run, type, hit Run.
- **shitGPT**: the app on its own; drop a `.bin` model (e.g. `shitgpt.bin` from the release) onto it.

The builds are unsigned: on Windows click *More info → Run anyway*; on macOS right-click
the app → *Open* the first time.

**Don't want to train?** The weights (`.bin`, `.gguf`, `.pt`) are in the
[v1.0 release](https://github.com/1stwbsm/shitGPT/releases/tag/v1.0); put them in `models/`.

## Layout

```
data/raw/     the dataset (.txt files)
training/     prepare.py, model.py, train.py, sample.py   (PyTorch)
export/       export_bin.py  -> .bin for the desktop app
              export_gguf.py -> .gguf for Ollama, plus Modelfile
app/          C inference engine (shitgpt.c/.h), terminal CLI, Qt 6 GUI
models/       trained weights (git-ignored; produced by the steps below)
```

## Train

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python training/prepare.py     # squash repetition, write data/train.bin + val.bin
.venv/bin/python training/train.py 4000  # ~9 min on an RTX 4050 -> models/shitgpt.pt
.venv/bin/python training/sample.py "i went to costco and"
```

`prepare.py` cuts any chunk repeated 4+ times in a row down to 4 copies (otherwise
megabytes of `BOMBBOMBBOMB` drown out everything else) and skips `Place1.txt` (Roblox XML).

## Desktop app (C + Qt 6)

```sh
sudo apt install qt6-base-dev cmake ninja-build   # Debian/Ubuntu
.venv/bin/python export/export_bin.py             # -> models/shitgpt.bin
cmake -S app -B app/build -G Ninja -DSHITGPT_NATIVE=ON && cmake --build app/build
app/build/shitgpt-gui models/shitgpt.bin
```

Add `-DSHITGPT_EMBED_MODEL=$PWD/models/shitgpt.bin` to also build `shitgpt-portable`, with
that model compiled in. `SHITGPT_NATIVE` tunes for your CPU; leave it off for binaries you
hand to other people. Release builds for Windows/macOS come from
`.github/workflows/build.yml` (push a `v*` tag, or run it by hand for test builds).

Drop a `.bin` onto the window (or Browse), set temperature / top-k / top-p / repeat
penalty / max length / seed, type a prompt, hit **Run** (Ctrl+Enter). Esc stops.
Runs on the CPU at ~350–500 bytes/s and matches PyTorch's greedy output byte-for-byte.

Terminal version: `app/build/shitgpt-cli models/shitgpt.bin "prompt" [max_bytes] [temperature] [seed]`

### `.bin` format

`"SGPT"`, u32 version (1), u32 vocab/ctx/n_layer/n_head/d, then little-endian f32
tensors in the order documented at the top of `export/export_bin.py`.

## Ollama

```sh
.venv/bin/python export/export_gguf.py            # -> models/shitgpt.gguf (no llama.cpp needed)
ollama create shitgpt -f export/Modelfile
ollama run shitgpt "BREAKING NEWS:"
```

It's a raw completion model: no chat template, it just keeps going from your prompt.
