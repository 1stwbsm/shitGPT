"""Train shitGPT. Usage: python train.py [iters]"""
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from model import GPT, Config

ROOT = Path(__file__).resolve().parent.parent
ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
BATCH, LR, WARMUP = 64, 1e-3, 200
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(1337)

train = np.fromfile(ROOT / "data" / "train.bin", dtype=np.uint16)
val = np.fromfile(ROOT / "data" / "val.bin", dtype=np.uint16)
cfg = Config()


def batch(data):
    ix = np.random.randint(0, len(data) - cfg.ctx - 1, BATCH)
    x = np.stack([data[i:i + cfg.ctx] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + cfg.ctx] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)


model = GPT(cfg).to(dev)
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params on {dev}")
opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.99), weight_decay=0.1)
amp = torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda")


def lr_at(i):
    if i < WARMUP:
        return LR * i / WARMUP
    return LR * 0.1 + 0.5 * LR * 0.9 * (1 + math.cos(math.pi * (i - WARMUP) / (ITERS - WARMUP)))


@torch.no_grad()
def evaluate():
    model.eval()
    out = {}
    for name, d in (("train", train), ("val", val)):
        losses = []
        for _ in range(20):
            with amp:
                losses.append(model(*batch(d))[1].item())
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


t0 = time.time()
best = float("inf")
for i in range(ITERS + 1):
    for g in opt.param_groups:
        g["lr"] = lr_at(i)
    if i % 250 == 0:
        l = evaluate()
        print(f"iter {i:5d}  train {l['train']:.3f}  val {l['val']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if l["val"] < best:
            best = l["val"]
            torch.save({"model": model.state_dict(), "config": asdict(cfg)}, ROOT / "models" / "shitgpt.pt")
    x, y = batch(train)
    with amp:
        _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

print(f"best val {best:.3f}, saved models/shitgpt.pt")
