"""Checkpoint loading: train.py checkpoints load, unexpected objects are refused."""

import os
import sys

import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model import GPT, GPTConfig, load_checkpoint  # noqa: E402


def test_train_style_checkpoint_round_trip(tmp_path):
    config = GPTConfig(block_size=16, vocab_size=64, n_layer=1, n_head=2, n_embd=16)
    model = GPT(config)
    optimizer = model.configure_optimizers(0.1, 6e-4, (0.9, 0.95), "cpu")
    x = torch.randint(0, 64, (2, 16))
    model(x, x)[1].backward()
    optimizer.step()
    path = tmp_path / "ckpt.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "config": config, "iter_num": 1, "best_val_loss": 1.5}, path)

    loaded = load_checkpoint(str(path))

    assert loaded["config"] == config
    restored = GPT(loaded["config"])
    restored.load_state_dict(loaded["model"])
    for name, tensor in model.state_dict().items():
        assert torch.equal(restored.state_dict()[name], tensor), name


class _Payload:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (os.mkdir, (self.marker,))


def test_malicious_checkpoint_is_refused_and_not_executed(tmp_path):
    marker = tmp_path / "pwned"
    path = tmp_path / "bad.pt"
    torch.save({"config": _Payload(str(marker))}, path)

    with pytest.raises(RuntimeError, match="Refused to load"):
        load_checkpoint(str(path))
    assert not marker.exists()
