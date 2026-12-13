"""The browser engine (docs/gpt.js) must give the same answers as the PyTorch model it was exported from."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from export_weights import export  # noqa: E402
from minigpt.model import GPT, Config, filter_logits  # noqa: E402
from minigpt.tokenizer import BPETokenizer  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
TEXT = "To be, or not to be: that is the question.\nWhether 'tis nobler in the mind to suffer\n" * 10
CFG = Config(vocab_size=300, context=16, layers=2, heads=2, width=32, dropout=0.0)

NODE = """
const fs = require('fs'), G = require(process.argv[2]);
const m = JSON.parse(fs.readFileSync(process.argv[3] + '/model.json'));
const buf = fs.readFileSync(process.argv[3] + '/model.bin');
const model = G.loadModel(m, buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
const tok = G.makeTokenizer(m.merges), q = JSON.parse(process.argv[4]);
const ids = tok.encode(q.text);
const greedy = [...G.generate(model, ids, 24, { temperature: 0 })];
const seeded = s => [...G.generate(model, ids, 12, { temperature: 0.9, topK: 40, topP: 0.9, seed: s })];
console.log(JSON.stringify({ ids, decoded: tok.decode(ids), logits: Array.from(model.logits(ids)), greedy,
  same: JSON.stringify(seeded(7)) === JSON.stringify(seeded(7)),
  kept: q.filters.map(f => Array.from(G.probabilities(q.row, f)).map(p => p > 0 ? 1 : 0)) }));
"""


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    torch.manual_seed(0)
    tok = BPETokenizer.train(TEXT, CFG.vocab_size)
    model = GPT(CFG).eval()
    out = tmp_path_factory.mktemp("model")
    export(model, tok.merges, out)
    script = out / "check.js"
    script.write_text(NODE)

    def call(text, row, filters):
        q = json.dumps({"text": text, "row": row, "filters": filters})
        res = subprocess.run(["node", str(script), str(ROOT / "docs" / "gpt.js"), str(out), q], capture_output=True, text=True, check=True)
        return json.loads(res.stdout)
    return tok, model, call


def test_tokenizer_matches_python(run):
    tok, _, call = run
    text = "To be, or not: zebra façade 日本  \n"
    got = call(text, [0.0], [{}])
    assert got["ids"] == tok.encode(text)
    assert got["decoded"] == text


def test_logits_match_pytorch_including_past_the_context_window(run):
    tok, model, call = run
    for text in ("To be", TEXT[:200]):                       # the second is longer than the 16-token window
        ids = tok.encode(text)
        with torch.no_grad():
            want = model(torch.tensor([ids[-CFG.context:]]))[0][0, -1]
        got = torch.tensor(call(text, [0.0], [{}])["logits"])
        assert torch.allclose(got, want, atol=1e-4), (got - want).abs().max()


def test_greedy_generation_matches_pytorch(run):
    from minigpt.model import generate
    tok, model, call = run
    ids = tok.encode("To be")
    want = generate(model, torch.tensor([ids]), 24, temperature=0)[0, len(ids):].tolist()
    got = call("To be", [0.0], [{}])
    assert got["greedy"] == want
    assert got["same"]                                       # a seed reproduces a sample


def test_top_k_and_top_p_keep_the_same_tokens(run):
    _, _, call = run
    row = torch.randn(50, generator=torch.Generator().manual_seed(3))
    filters = [{"topK": 5}, {"topP": 0.6}, {"topK": 10, "topP": 0.5}]
    got = call("x", row.tolist(), filters)["kept"]
    for f, kept in zip(filters, got, strict=True):
        want = torch.isfinite(filter_logits(row, top_k=f.get("topK"), top_p=f.get("topP"))).int().tolist()
        assert kept == want, f
