"""Export a trained checkpoint for the in-browser demo.

    python export_weights.py        # reads out/model.pt and out/tokenizer.json, writes docs/model/

Writes model.bin (float32, little-endian, tensors back to back) and model.json (config, merges and the
offset and shape of every tensor). The output layer shares weights with the token embedding, so it is stored once.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from minigpt.model import GPT  # noqa: E402


def export(model: GPT, merges: list, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tensors, chunks, offset = {}, [], 0
    for name, t in model.state_dict().items():
        if name == "head.weight":   # tied to tokens.weight
            continue
        a = t.detach().cpu().float().numpy().astype("<f4")
        tensors[name] = {"offset": offset, "shape": list(a.shape)}
        chunks.append(a.tobytes())
        offset += a.size
    (out / "model.bin").write_bytes(b"".join(chunks))
    manifest = {"config": model.cfg.__dict__, "merges": [list(m) for m in merges], "tensors": tensors}
    (out / "model.json").write_text(json.dumps(manifest, separators=(",", ":")))
    return manifest


def main() -> None:
    from minigpt.model import Config
    from minigpt.tokenizer import BPETokenizer

    tok = BPETokenizer.load(ROOT / "out" / "tokenizer.json")
    model = GPT(Config())
    model.load_state_dict(torch.load(ROOT / "out" / "model.pt", map_location="cpu"))
    m = export(model, tok.merges, ROOT / "docs" / "model")
    print(f"exported {len(m['tensors'])} tensors,", (ROOT / "docs" / "model" / "model.bin").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
