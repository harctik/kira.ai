"""Training loop behaviour: schedule, saving, resuming, fine-tuning, and tool flags."""

import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import train  # noqa: E402
from model import load_checkpoint  # noqa: E402
from personal_data import PersonalDataEngine  # noqa: E402
from prepare_sft_data import parse_args as parse_sft_args  # noqa: E402


def make_data(path, vocab_size=64):
    path.mkdir()
    rng = np.random.default_rng(0)
    for name in ("train.bin", "val.bin"):
        rng.integers(0, vocab_size, 400, dtype=np.uint16).tofile(path / name)
    with open(path / "meta.pkl", "wb") as f:
        pickle.dump({"vocab_size": vocab_size}, f)
    return path


def run(data, out, *extra):
    train.main(["--data-dir", str(data), "--out-dir", str(out), "--model-size", "toy", "--block-size", "8",
                "--batch-size", "2", "--gradient-accumulation-steps", "1", "--eval-interval", "2",
                "--eval-iters", "1", "--warmup-iters", "1", "--device", "cpu", *extra])


def test_decay_follows_max_iters_unless_given():
    assert train.parse_args(["--max-iters", "1500"]).lr_decay_iters == 1500
    assert train.parse_args(["--max-iters", "1500", "--lr-decay-iters", "900"]).lr_decay_iters == 900


def test_schedule_reaches_the_minimum_on_the_last_step():
    args = train.parse_args(["--max-iters", "100", "--warmup-iters", "10"])
    assert train.get_lr(10, args) == pytest.approx(args.learning_rate)
    assert train.get_lr(100, args) == pytest.approx(args.min_lr)


def test_schedule_when_the_run_is_no_longer_than_the_warmup():
    args = train.parse_args(["--max-iters", "200", "--warmup-iters", "200"])
    assert train.get_lr(200, args) == pytest.approx(args.min_lr)


def test_resume_continues_from_the_saved_step(tmp_path, capsys):
    data, out = make_data(tmp_path / "data"), tmp_path / "out"

    run(data, out, "--max-iters", "2", "--resume")
    assert load_checkpoint(str(out / "last.pt"))["iter_num"] == 2
    assert (out / "ckpt.pt").exists()
    assert not list(out.glob("*.tmp"))

    run(data, out, "--max-iters", "4", "--resume")
    printed = capsys.readouterr().out
    assert "Resuming from" in printed
    assert load_checkpoint(str(out / "last.pt"))["iter_num"] == 4

    run(data, out, "--max-iters", "4", "--resume")
    assert "already reached step 4" in capsys.readouterr().out


def test_fine_tuning_needs_a_matching_checkpoint(tmp_path):
    data, out = make_data(tmp_path / "data"), tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        run(data, out, "--max-iters", "1", "--init-from", str(tmp_path / "missing.pt"))

    run(data, out, "--max-iters", "1")
    other = make_data(tmp_path / "other", vocab_size=128)
    with pytest.raises(RuntimeError, match="size mismatch"):
        run(other, tmp_path / "out2", "--max-iters", "1", "--init-from", str(out / "ckpt.pt"))


def test_either_sft_source_can_be_turned_off():
    defaults = parse_sft_args([])
    assert defaults.include_dolly and defaults.include_oasst
    only_dolly = parse_sft_args(["--no-include-oasst"])
    assert only_dolly.include_dolly and not only_dolly.include_oasst


@pytest.mark.parametrize("chunk_size", [1, 50, 100, 500])
def test_indexing_skips_env_files_at_any_chunk_size(tmp_path, chunk_size):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "notes.md").write_text("alpha beta gamma delta " * 40, encoding="utf-8")
    (docs / ".env").write_text("EXAMPLE_SETTING=placeholder-value-for-test\n", encoding="utf-8")
    (docs / "local.env").write_text("EXAMPLE_SETTING=placeholder-value-for-test\n", encoding="utf-8")

    engine = PersonalDataEngine(index_file=str(tmp_path / "index.json"))
    assert engine.index_directory(str(docs), chunk_size=chunk_size) > 0
    assert {os.path.basename(c.filepath) for c in engine.chunks} == {"notes.md"}


def test_printing_non_latin_text_to_a_legacy_code_page():
    env = dict(os.environ, PYTHONIOENCODING="cp1252")
    result = subprocess.run(
        [sys.executable, "-c", "from console import use_utf8; use_utf8(); print('\\u0c15 \\U0001F600')"],
        cwd=PROJECT_ROOT, env=env, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.decode("utf-8").strip() == "క \U0001F600"
