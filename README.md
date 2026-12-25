<img src="docs/mark.svg" alt="kira.ai logo" width="72">

# kira.ai

PyTorch code for training a byte-level BPE tokenizer and a small decoder-only transformer on public text datasets, plus a few Python tools that run on your own computer.

This repository is code, not a released model. It does not include trained weights, a tokenizer file or training data, so `chat.py` works only after you have prepared data and trained a checkpoint yourself.

## What is here

| File | What it does |
|---|---|
| `model.py` | A compact GPT in the nanoGPT style: learned position embeddings, LayerNorm, GELU feed-forward, causal multi-head attention, tied embedding and output weights. Also holds the checkpoint loader. |
| `train.py` | Trains `model.py`: AdamW, warm-up and cosine decay, gradient accumulation and clipping, mixed precision on a GPU. Saves `ckpt.pt` when validation loss improves, and at the last step if that step is evaluated. |
| `chat.py` | Loads a checkpoint and tokenizer for chat or raw completion with temperature and top-k sampling. |
| `model_scale.py` | A second transformer with rotary position embeddings (RoPE), RMSNorm, SwiGLU, grouped-query attention on the larger presets, and dynamic INT8 quantization of linear layers. `train.py` and `chat.py` do not use it. |
| `server.py`, `tools.py` | A local web page that maps keywords to laptop tools. |
| `personal_data.py` | Keyword search over local text files. |
| `evolution.py` | Keeps a local log of interactions. |

The RoPE, RMSNorm, SwiGLU and grouped-query features exist only in `model_scale.py`. The model you can train and chat with is the one in `model.py`.

## Model sizes

`train.py --model-size` builds `model.py`. Counts are for the default 512-token context and an 8,192-token vocabulary, with tied weights counted once.

| Size | Parameters | Width | Layers | Heads |
|---|---|---|---|---|
| `toy` | 1.90M | 128 | 4 | 4 |
| `15m` | 13.96M | 384 | 6 | 6 |
| `30m` | 29.63M | 512 | 8 | 8 |

The files in `config/` are nanoGPT-style settings for the two larger sizes. `train.py` does not read them; it takes command-line options.

`model_scale.py` defines five presets. These are architecture definitions; there is no training script for them here.

| Preset | Parameters | Width | Layers | Heads / KV heads | Context |
|---|---|---|---|---|---|
| `15m` | 13.8M | 384 | 6 | 6 / 6 | 1,024 |
| `125m` | 91.2M | 768 | 12 | 12 / 12 | 1,024 |
| `500m` | 272.6M | 1,024 | 24 | 16 / 4 | 1,024 |
| `1b` | 985.7M | 2,048 | 22 | 16 / 4 | 2,048 |
| `3b` | 2,843.9M | 3,072 | 28 | 24 / 8 | 2,048 |

## INT8 timing on a laptop CPU

One forward pass over 128 tokens, measured with `python -m benchmarks.int8_cpu_latency` on an Intel Core i7-1360P with 2 threads, PyTorch 2.12.1 (CPU build), Python 3.10.2 and Windows 11. Each run averages 15 passes after 3 warm-up passes. The ranges come from two runs.

| Preset | FP32 | INT8 |
|---|---|---|
| `15m` (13.8M) | 41 to 44 ms | 27 to 29 ms |
| `125m` (91.2M) | 294 to 297 ms | 145 to 147 ms |

Your numbers will depend on hardware and load. There is no KV cache, so every pass recomputes the whole context. This is not a text generation speed, and it says nothing about output quality.

## Setup

Python 3.10 or newer. PyTorch 2.5 or newer is needed to load checkpoints.

```bash
git clone https://github.com/harctik/kira.ai.git
cd kira.ai
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux or macOS
source .venv/bin/activate

pip install -r requirements.txt
python -m pytest tests -v
```

The tests cover the local server's request checks, checkpoint loading, and a few basics of the file, shell and memory code. They do not measure model quality or run the data scripts. CI runs them on Python 3.10 and 3.11.

## Data, training and chat

```bash
# 1. Download text, train the tokenizer, write data/kira/
python prepare_data.py

# 2. Pretrain (a GPU is strongly advised)
python train.py --model-size 15m

# 3. Optional: fine-tune on dialogue, starting from the pretrained weights
python prepare_sft_data.py
python train.py --data-dir data/kira_sft --out-dir out_sft --model-size 15m --init-from out/ckpt.pt --learning-rate 2e-4 --max-iters 1500

# 4. Chat (use --ckpt out/ckpt.pt if you skipped step 3)
python chat.py --ckpt out_sft/ckpt.pt
```

`--init-from` loads model weights only; the optimizer and step count start fresh. There is also a Colab notebook, `kira_training_colab.ipynb`.

The data scripts load public datasets from Hugging Face:

| Script | Sources |
|---|---|
| `prepare_data.py` | English Wikipedia (50,000 articles by default). Project Gutenberg books (PG-19) with `--include-books`. |
| `prepare_code_data.py` | `pacovaldez/stackoverflow-questions` and `iamtarun/python_code_instructions_18k_alpaca`. |
| `prepare_sft_data.py` | Dolly 15k and the English messages in OpenAssistant OASST1. |
| `ingest_cloned_repos.py` | `.py`, `.md` and `.jsonl` files from repositories you cloned into `data/repos`. It writes to `data/kira_code`, the same folder as `prepare_code_data.py`. |

The project aims to train on human-written text, but nothing in the code checks who or what wrote a sample. Read each dataset's card for its origin and terms. `prepare_data.py` passes `trust_remote_code=True` to `load_dataset`, which can let a dataset repository run its own Python on your machine, depending on your `datasets` version. Check that you are comfortable with that before running it. The tests do not exercise the downloads.

### Checkpoints

`chat.py` and `train.py --init-from` load checkpoints with `torch.load(..., weights_only=True)`, adding only the project's `GPTConfig` class to the allowlist. A file containing other unexpected objects is refused. `train.py` also reads `meta.pkl` from the data folder with Python's `pickle`, which can run code, so only train on data folders you created or trust.

## Local web bridge

```bash
python server.py
# open http://127.0.0.1:8080/
```

![The local web page, with actions off, after listing a demo folder](docs/assets/local-ui.png)

The page matches whole words in your message. No language model is connected to it.

| Message | Result | Needs `--enable-actions` |
|---|---|---|
| contains `status`, `battery`, `cpu` or `ram` | OS, CPU, memory, disk and battery readings | No |
| contains `list files`, `show files` or `dir` | First 25 entries of the folder the server was started in | No |
| contains `consolidate memory` or `evolve` | Writes a summary note to `memory/` | Yes |
| starts with `run:` | Runs the rest as a shell command | Yes |

To allow the last two:

```bash
python server.py --enable-actions
```

The server then prints a URL ending in a random token, new on every run. Open that exact URL. Use `--port` to change the port.

What the server checks:

* It listens on `127.0.0.1` only. Phones and other computers cannot connect.
* Requests must carry a local `Host` header (`127.0.0.1`, `localhost` or `[::1]` with the server's port), and requests from another web origin are rejected.
* Chat requests must be `application/json`, no larger than 64 KiB, and valid JSON.
* Actions are off by default. When on, each one needs the token.
* The page inserts replies and tool output as text, not HTML.

There is **no sandbox**. A `run:` command has the same rights as your user account, and anyone who gets the token while the server is running can use it. The read-only messages need no token, so other programs or users on the same computer can request them. The connection is plain HTTP, so do not expose it through a proxy, tunnel or port forward.

Handled messages and their output, including command output, are saved unencrypted to `memory/interactions.jsonl`. The `memory/` folder is ignored by git.

## Other tools

`tools.py` can run shell commands, read, write and list files, open links or apps, and report system status. Calling it from your own Python code involves none of the server's checks.

`personal_data.py` splits text and code files into chunks and ranks them by shared keywords. It is not semantic or embedding search, does not read PDFs, and is not connected to the chat or the server. It indexes `.log` files along with text and code, and skips `.env` files. Still, choose folders with care.

`evolution.py` records interactions and stored facts, writes a summary note, and can export prompt and response pairs as JSONL. It does not train or change a model, and the export is not wired into `train.py`.

## Author

Built by Avvari Naga Harthikanand (Harthik), Bangalore, Karnataka, India.

* LinkedIn: https://www.linkedin.com/in/harthik
* GitHub: https://github.com/harctik
* Email: harthikanand90@gmail.com
