"""
The website's tokenizer playground (docs/bpe.js) must learn the same merges and
produce the same pieces as the tokenizer prepare_data.py trains.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

tokenizers = pytest.importorskip("tokenizers")

from prepare_data import train_bpe_tokenizer  # noqa: E402

BPE_JS = Path(__file__).resolve().parents[1] / "docs" / "bpe.js"
NODE = shutil.which("node")

RUN = """
const bpe = require(process.argv[1]);
const text = JSON.parse(require("fs").readFileSync(0, "utf8"));
const result = bpe.train(text);
process.stdout.write(JSON.stringify({
  merges: result.merges.map((m) => [m.left, m.right]),
  tokens: result.stages[result.stages.length - 1].flat().map((piece) => piece.t),
}));
"""

TEXTS = {
    "sentence": "the cat sat on the mat. the bat sat on the hat.",
    "repeated_letters": "aaaa aaaaa aaaaaaa aaaa",
    "accents": "héllo héllo naïve café café crème brûlée",
    "emoji": "\U0001F642\U0001F642\U0001F642 ok \U0001F642 ok \U0001F680\U0001F680",
    "telugu": "నమస్కారం ప్రపంచం నమస్కారం",
    "whitespace": "a  b\n\n c   d  \n  a  b\t\tc  d  ",
    "contractions": "it's don't we're I'm you'll they've it's don't",
    "numbers": "3.14 3.14 100,000 !!! ?! -> -> 2026 2026",
    "code": "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n",
    "no_pairs": "xyz",
    "single": "x",
    "joined_emoji": "\U0001F469\u200d\U0001F4BB \U0001F1EE\U0001F1F3 \U0001F469\u200d\U0001F4BB \U0001F1EE\U0001F1F3",
    "mixed_scripts": "\u0645\u0631\u062d\u0628\u0627 \u4f60\u597d \u0645\u0631\u062d\u0628\u0627 \u4f60\u597d caf\u00e9",
    "crlf": "a\tb\r\n\r\n   c a\tb\r\n",
    "one_long_run": "a" * 2000,
    "markup": "<img src=x onerror=alert(1)> <img src=x>",
    "long": " ".join(
        f"the model reads token {i % 17} and predicts the next token from the tokens before it."
        for i in range(60)
    ),
}


@pytest.mark.skipif(NODE is None, reason="Node is needed to run docs/bpe.js")
@pytest.mark.parametrize("name", sorted(TEXTS))
def test_playground_matches_python_tokenizer(name, tmp_path):
    text = TEXTS[name]
    train_bpe_tokenizer([text], 8192, str(tmp_path))
    path = tmp_path / "tokenizer.json"
    expected_merges = json.loads(path.read_text(encoding="utf-8"))["model"]["merges"]
    expected_merges = [m.split(" ") if isinstance(m, str) else m for m in expected_merges]
    expected_tokens = tokenizers.Tokenizer.from_file(str(path)).encode(text).tokens

    done = subprocess.run(
        [NODE, "-e", RUN, str(BPE_JS)],
        input=json.dumps(text).encode("utf-8"),
        capture_output=True,
        check=True,
    )
    got = json.loads(done.stdout.decode("utf-8"))

    assert got["merges"] == expected_merges
    assert got["tokens"] == expected_tokens
