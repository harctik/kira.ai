"""
train.py - Pre-training loop for Kira LLM
Runs on Google Colab (free T4 GPU), Kaggle, or local machine.
Uses memory-mapped binary files (train.bin / val.bin) for instant loading and minimal RAM usage.
"""

import os
import time
import math
import pickle
import argparse
from contextlib import nullcontext
import numpy as np
import torch

from console import use_utf8
from model import GPTConfig, GPT, load_checkpoint


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train Kira LLM from scratch")
    parser.add_argument("--data-dir", type=str, default="data/kira", help="Directory with train.bin, val.bin, meta.pkl")
    parser.add_argument("--out-dir", type=str, default="out", help="Directory to save checkpoints")
    
    # Model architecture options (~14M or ~30M)
    parser.add_argument("--model-size", type=str, default="15m", choices=["15m", "30m", "toy"],
                        help="Pre-configured model size: '15m' (~14M params), '30m' (~30M params), 'toy' (~1.9M, for testing)")
    parser.add_argument("--block-size", type=int, default=512, help="Context window length (default: 512 tokens)")
    
    # Training hyperparams
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size per micro-step")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4, help="Gradient accumulation steps (effective batch: batch_size * grad_accum)")
    parser.add_argument("--max-iters", type=int, default=5000, help="Total training iterations")
    parser.add_argument("--learning-rate", type=float, default=6e-4, help="Peak learning rate")
    parser.add_argument("--min-lr", type=float, default=6e-5, help="Minimum learning rate after cosine decay")
    parser.add_argument("--warmup-iters", type=int, default=200, help="Linear warmup iterations")
    parser.add_argument("--lr-decay-iters", type=int, default=None,
                        help="Iteration where cosine decay reaches --min-lr (default: --max-iters)")
    parser.add_argument("--weight-decay", type=float, default=1e-1, help="AdamW weight decay")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping norm")
    
    # Initialization and checkpoint loading
    parser.add_argument("--init-from", type=str, default="scratch",
                        help="'scratch' to start from zero, or a checkpoint whose weights start a new run (fine-tuning)")
    parser.add_argument("--resume", action="store_true",
                        help="Continue the run saved in --out-dir (weights, optimizer and step). "
                             "Starts fresh if nothing is saved there yet")
    
    # Evaluation and logging
    parser.add_argument("--eval-interval", type=int, default=250, help="Evaluation every N iterations")
    parser.add_argument("--eval-iters", type=int, default=50, help="Number of batches to evaluate on")
    parser.add_argument("--log-interval", type=int, default=10, help="Log to terminal every N iterations")
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cuda', or 'cpu'")
    
    args = parser.parse_args(argv)
    if args.lr_decay_iters is None:
        args.lr_decay_iters = args.max_iters
    return args


def get_lr(it, args):
    """Linear warmup, then cosine decay from the peak rate down to --min-lr."""
    if it < args.warmup_iters:
        return args.learning_rate * it / args.warmup_iters
    if it >= args.lr_decay_iters:
        return args.min_lr
    decay_ratio = (it - args.warmup_iters) / (args.lr_decay_iters - args.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return args.min_lr + coeff * (args.learning_rate - args.min_lr)


def save_checkpoint(checkpoint, path):
    """Write to a temporary file first, so an interrupted save cannot damage the old one."""
    tmp_path = path + ".tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)


def find_resume_checkpoint(out_dir):
    """The newest saved state of a run: last.pt, or ckpt.pt from older runs."""
    for name in ("last.pt", "ckpt.pt"):
        path = os.path.join(out_dir, name)
        if os.path.exists(path):
            return path
    return None


def load_weights(model, state_dict):
    """Strict load: every tensor must be present and have the same shape."""
    prefix = '_orig_mod.'  # added by torch.compile
    model.load_state_dict({k[len(prefix):] if k.startswith(prefix) else k: v for k, v in state_dict.items()})


def get_model_config(model_size, block_size, vocab_size):
    if model_size == "toy":
        return GPTConfig(block_size=block_size, vocab_size=vocab_size, n_layer=4, n_head=4, n_embd=128)
    elif model_size == "15m":
        # 13.96M parameters at block_size 512, vocab 8192: 6 layers, 6 heads, 384 embedding dim
        return GPTConfig(block_size=block_size, vocab_size=vocab_size, n_layer=6, n_head=6, n_embd=384)
    elif model_size == "30m":
        # 29.63M parameters at block_size 512, vocab 8192: 8 layers, 8 heads, 512 embedding dim
        return GPTConfig(block_size=block_size, vocab_size=vocab_size, n_layer=8, n_head=8, n_embd=512)
    else:
        raise ValueError(f"Unknown model size: {model_size}")


def get_batch(data, batch_size, block_size, device, device_type):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    if device_type == 'cuda':
        # Pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


def main(argv=None):
    use_utf8()
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Device configuration
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    device_type = 'cuda' if 'cuda' in device else 'cpu'

    # Mixed precision setup
    # bfloat16 needs compute capability 8 or newer; older cards use float16 with loss scaling.
    bf16 = device_type == 'cuda' and torch.cuda.get_device_capability(device)[0] >= 8
    dtype = 'bfloat16' if bf16 else 'float16'
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
    scaler = torch.amp.GradScaler('cuda', enabled=(device_type == 'cuda' and dtype == 'float16'))

    print("=" * 60)
    print("  Kira LLM - Training")
    print(f"  Device: {device} ({torch.cuda.get_device_name(0) if device_type == 'cuda' else 'CPU'})")
    print(f"  Precision: {dtype if device_type == 'cuda' else 'float32'}")
    print("=" * 60)

    # 2. Load dataset metadata and memory-map .bin files
    train_bin = os.path.join(args.data_dir, "train.bin")
    val_bin = os.path.join(args.data_dir, "val.bin")
    meta_path = os.path.join(args.data_dir, "meta.pkl")

    if not os.path.exists(train_bin) or not os.path.exists(val_bin):
        raise FileNotFoundError(f"Missing data in {args.data_dir}. Run prepare_data.py first!")

    vocab_size = 8192
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
            vocab_size = meta["vocab_size"]
            print(f"Loaded metadata from {meta_path}: vocab_size = {vocab_size}")

    train_data = np.memmap(train_bin, dtype=np.uint16, mode='r')
    val_data = np.memmap(val_bin, dtype=np.uint16, mode='r')
    print(f"Training tokens:   {len(train_data):,}")
    print(f"Validation tokens: {len(val_data):,}")

    # 3. Initialize Model
    saved = None
    resume_path = find_resume_checkpoint(args.out_dir) if args.resume else None
    if resume_path:
        print(f"\nResuming from {resume_path}...")
        saved = load_checkpoint(resume_path, map_location=device)
        config = saved['config']  # the run keeps the shape it started with
        model = GPT(config)
        load_weights(model, saved['model'])
    else:
        if args.resume:
            print(f"\nNothing to resume in {args.out_dir}; starting a new run.")
        config = get_model_config(args.model_size, args.block_size, vocab_size)
        model = GPT(config)
        if args.init_from != "scratch":
            if not os.path.exists(args.init_from):
                raise FileNotFoundError(f"--init-from checkpoint not found: {args.init_from}")
            print(f"\nLoading weights from {args.init_from}...")
            load_weights(model, load_checkpoint(args.init_from, map_location=device)['model'])

    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print("\nModel initialized:")
    print(f"  Layers: {config.n_layer}, Heads: {config.n_head}, Embd: {config.n_embd}, Block: {config.block_size}")
    print(f"  Total Parameters: {total_params / 1e6:.2f}M")
    print(f"  Effective Batch Size: {args.batch_size * args.gradient_accumulation_steps * config.block_size:,} tokens/iter")

    # 4. Optimizer and Learning Rate Scheduler
    optimizer = model.configure_optimizers(args.weight_decay, args.learning_rate, (0.9, 0.95), device_type)

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split, data in [('train', train_data), ('val', val_data)]:
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                X, Y = get_batch(data, args.batch_size, config.block_size, device, device_type)
                with ctx:
                    _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    # 5. Training Loop
    best_val_loss = float('inf')
    start_iter = 0  # optimizer steps already completed
    if saved:
        optimizer.load_state_dict(saved['optimizer'])
        if saved.get('scaler'):
            scaler.load_state_dict(saved['scaler'])
        start_iter = saved['iter_num']
        best_val_loss = saved['best_val_loss']
        if start_iter >= args.max_iters:
            print(f"This run already reached step {start_iter}. Raise --max-iters to train further.")
            return
    else:
        losses = estimate_loss()
        print(f"Step     0 | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f}")

    print("\nStarting training loop...")
    t0 = time.time()

    for iter_num in range(start_iter + 1, args.max_iters + 1):
        # Update learning rate
        lr = get_lr(iter_num, args)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # Forward & Backward with Gradient Accumulation
        optimizer.zero_grad(set_to_none=True)
        for micro_step in range(args.gradient_accumulation_steps):
            X, Y = get_batch(train_data, args.batch_size, config.block_size, device, device_type)
            with ctx:
                logits, loss = model(X, Y)
                loss = loss / args.gradient_accumulation_steps

            scaler.scale(loss).backward()

        # Clip gradients & step optimizer
        if args.grad_clip != 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        scaler.step(optimizer)
        scaler.update()

        # Timing and logging
        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        if iter_num % args.log_interval == 0:
            tokens_per_sec = (args.batch_size * args.gradient_accumulation_steps * config.block_size) / max(dt, 1e-5)
            loss_val = loss.item() * args.gradient_accumulation_steps
            print(f"Iter {iter_num:5d} | Loss: {loss_val:.4f} | Time: {dt*1000:.1f}ms | {tokens_per_sec:,.0f} tok/s")

        # Evaluate and save: last.pt is the newest state, ckpt.pt the best one so far
        if iter_num % args.eval_interval == 0 or iter_num == args.max_iters:
            losses = estimate_loss()
            print(f"Step {iter_num:5d} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} | LR: {lr:.2e}")
            improved = losses['val'] < best_val_loss
            if improved:
                best_val_loss = losses['val']
            checkpoint = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict(),
                'config': config,
                'iter_num': iter_num,
                'best_val_loss': best_val_loss,
            }
            save_checkpoint(checkpoint, os.path.join(args.out_dir, "last.pt"))
            if improved:
                ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
                save_checkpoint(checkpoint, ckpt_path)
                print(f"  >>> Saved best checkpoint to {ckpt_path} (val_loss: {best_val_loss:.4f})")
            t0 = time.time()

    print("\nTraining completed successfully!")
    print(f"Final checkpoint: {os.path.join(args.out_dir, 'ckpt.pt')}")


if __name__ == "__main__":
    main()
