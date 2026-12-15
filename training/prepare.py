"""Build the shitGPT training corpus as raw UTF-8 bytes (vocab = 256)."""
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SKIP = {"Place1.txt"}  # Roblox place XML, not text anyone wants generated

# Any 1-60 char chunk repeated 4+ times in a row gets cut down to 4 copies.
# Keeps the "SHIT THE CHEESE! SHIT THE CHEESE!" energy without megabytes of it.
REPEAT = re.compile(r"(.{1,60}?)\1{4,}", re.S)


def squash(text: str) -> str:
    prev = None
    while prev != text:
        prev, text = text, REPEAT.sub(lambda m: m.group(1) * 4, text)
    return text


parts = []
for f in sorted((ROOT / "data" / "raw").glob("*.txt")):
    if f.name in SKIP:
        continue
    raw = f.read_text("utf-8", errors="replace").replace("\r\n", "\n")
    clean = squash(raw)
    print(f"{f.name:30s} {len(raw):>9,} -> {len(clean):>9,} chars")
    parts.append(clean)

EOT = 256  # <|endoftext|> between files
ids = []
for p in parts:
    ids.extend(p.encode("utf-8"))
    ids.append(EOT)
data = np.array(ids, dtype=np.uint16)

# Every 20th 4 KiB block goes to validation, so val covers every file.
blocks = np.array_split(data, max(1, len(data) // 4096))
train = np.concatenate([b for i, b in enumerate(blocks) if i % 20])
val = np.concatenate([b for i, b in enumerate(blocks) if i % 20 == 0])
train.tofile(ROOT / "data" / "train.bin")
val.tofile(ROOT / "data" / "val.bin")
print(f"total {len(data):,} tokens  (train {len(train):,} / val {len(val):,})")
