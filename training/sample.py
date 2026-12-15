"""Talk to shitGPT. Usage: python sample.py ["prompt"] [n_bytes] [temperature]"""
import sys
from pathlib import Path

import torch

from model import GPT, Config

dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(Path(__file__).resolve().parent.parent / "models" / "shitgpt.pt", map_location=dev)
model = GPT(Config(**ck["config"])).to(dev).eval()
model.load_state_dict(ck["model"])

prompt = sys.argv[1] if len(sys.argv) > 1 else "\n"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 600
temp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.9

idx = torch.tensor([list(prompt.encode())], device=dev)
out = model.generate(idx, n, temperature=temp)
print(bytes(t for t in out[0].tolist() if t < 256).decode("utf-8", errors="replace"))
