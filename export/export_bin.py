"""Export shitgpt.pt to the .bin format the shitGPT app loads.

Layout (little-endian):
  char[4]  "SGPT"
  u32      version (1)
  u32      vocab, ctx, n_layer, n_head, d
  f32[]    tok_emb [vocab, d], pos_emb [ctx, d]
           per layer: ln1.w [d], ln1.b [d], qkv.w [3d, d], qkv.b [3d],
                      proj.w [d, d], proj.b [d], ln2.w [d], ln2.b [d],
                      fc.w [4d, d], fc.b [4d], fc2.w [d, 4d], fc2.b [d]
           lnf.w [d], lnf.b [d]
  The output head shares weights with tok_emb.
Usage: python export_bin.py [out.bin]
"""
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "shitgpt.bin"

ck = torch.load(ROOT / "models" / "shitgpt.pt", map_location="cpu")
c, sd = ck["config"], ck["model"]
assert torch.equal(sd["tok.weight"], sd["head.weight"]), "expected tied output head"

order = ["tok.weight", "pos.weight"]
for i in range(c["n_layer"]):
    p = f"blocks.{i}."
    order += [p + n for n in ("ln1.weight", "ln1.bias", "qkv.weight", "qkv.bias", "proj.weight", "proj.bias",
                              "ln2.weight", "ln2.bias", "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias")]
order += ["ln.weight", "ln.bias"]

with open(OUT, "wb") as f:
    f.write(b"SGPT" + struct.pack("<6I", 1, c["vocab"], c["ctx"], c["n_layer"], c["n_head"], c["d"]))
    for k in order:
        f.write(sd[k].float().contiguous().numpy().astype("<f4").tobytes())
print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
