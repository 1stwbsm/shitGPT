"""Export shitgpt.pt to a GGUF file Ollama can run (llama.cpp "gpt2" architecture).

No llama.cpp checkout needed: this writes GGUF v3 directly. The tokenizer is a
GPT-2-style BPE with only the 256 byte tokens (+ <|endoftext|>) and no merges,
so llama.cpp tokenizes byte-by-byte, matching how the model was trained.
"""
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "shitgpt.gguf"
ALIGN = 32

# GGUF value types
U32, I32, F32, BOOL, STR, ARR = 4, 5, 6, 7, 8, 9


def gpt2_byte_chars():
    """GPT-2's printable stand-in character for each byte 0..255."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    m = dict(zip(bs, cs))
    return [chr(m[b]) for b in range(256)]


def s(x: str) -> bytes:
    b = x.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv(key, typ, val, elem=None) -> bytes:
    out = s(key) + struct.pack("<I", typ)
    if typ == STR:
        return out + s(val)
    if typ == ARR:
        out += struct.pack("<IQ", elem, len(val))
        if elem == STR:
            return out + b"".join(s(v) for v in val)
        return out + b"".join(struct.pack({I32: "<i", U32: "<I", F32: "<f"}[elem], v) for v in val)
    return out + struct.pack({U32: "<I", I32: "<i", F32: "<f", BOOL: "<?"}[typ], val)


ck = torch.load(ROOT / "models" / "shitgpt.pt", map_location="cpu")
cfg, sd = ck["config"], ck["model"]
d, L = cfg["d"], cfg["n_layer"]
EOT = 256

tensors = {
    "token_embd.weight": sd["tok.weight"],
    "position_embd.weight": sd["pos.weight"],
    "output_norm.weight": sd["ln.weight"],
    "output_norm.bias": sd["ln.bias"],
    "output.weight": sd["head.weight"],
}
for i in range(L):
    p, g = f"blocks.{i}.", f"blk.{i}."
    for ours, theirs in [("ln1", "attn_norm"), ("qkv", "attn_qkv"), ("proj", "attn_output"),
                         ("ln2", "ffn_norm"), ("mlp.0", "ffn_up"), ("mlp.2", "ffn_down")]:
        tensors[g + theirs + ".weight"] = sd[p + ours + ".weight"]
        tensors[g + theirs + ".bias"] = sd[p + ours + ".bias"]

tokens = gpt2_byte_chars() + ["<|endoftext|>"]
assert len(tokens) == cfg["vocab"]
meta = [
    kv("general.architecture", STR, "gpt2"),
    kv("general.name", STR, "shitGPT"),
    kv("general.file_type", U32, 0),  # all F32
    kv("gpt2.context_length", U32, cfg["ctx"]),
    kv("gpt2.embedding_length", U32, d),
    kv("gpt2.feed_forward_length", U32, 4 * d),
    kv("gpt2.block_count", U32, L),
    kv("gpt2.attention.head_count", U32, cfg["n_head"]),
    kv("gpt2.attention.layer_norm_epsilon", F32, 1e-5),
    kv("tokenizer.ggml.model", STR, "gpt2"),
    kv("tokenizer.ggml.pre", STR, "gpt-2"),
    kv("tokenizer.ggml.tokens", ARR, tokens, STR),
    kv("tokenizer.ggml.token_type", ARR, [1] * 256 + [3], I32),
    kv("tokenizer.ggml.merges", ARR, [], STR),
    kv("tokenizer.ggml.bos_token_id", U32, EOT),
    kv("tokenizer.ggml.eos_token_id", U32, EOT),
    kv("tokenizer.ggml.add_bos_token", BOOL, False),
]

arrays, infos, offset = [], [], 0
for name, t in tensors.items():
    a = t.float().contiguous().numpy()
    dims = a.shape[::-1]  # ggml lists dimensions innermost-first
    infos.append(s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims)
                 + struct.pack("<IQ", 0, offset))  # type 0 = F32
    arrays.append(a)
    offset += -(-a.nbytes // ALIGN) * ALIGN

with open(OUT, "wb") as f:
    f.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)))
    f.write(b"".join(meta) + b"".join(infos))
    f.write(b"\0" * (-f.tell() % ALIGN))
    for a in arrays:
        f.write(a.tobytes())
        f.write(b"\0" * (-a.nbytes % ALIGN))
print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(tensors)} tensors)")
