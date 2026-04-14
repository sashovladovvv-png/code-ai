import argparse
import math
import os
import numpy as np
import torch
from tqdm import tqdm

from dataset import ByteTokenizer
from model import GPT, GPTConfig
from utils import append_csv, append_jsonl, count_parameters, load_json, now_iso, save_json, set_seed

def get_batch(data, batch_size, block_size, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss(model, train_data, val_data, eval_iters, batch_size, block_size, device):
    out = {}
    model.eval()
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(data, batch_size, block_size, device)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

def get_lr(step, cfg):
    if step < cfg["warmup_iters"]:
        return cfg["learning_rate"] * step / max(1, cfg["warmup_iters"])
    if step > cfg["lr_decay_iters"]:
        return cfg["min_lr"]
    decay_ratio = (step - cfg["warmup_iters"]) / max(1, cfg["lr_decay_iters"] - cfg["warmup_iters"])
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg["min_lr"] + coeff * (cfg["learning_rate"] - cfg["min_lr"])

def save_checkpoint(path, model, optimizer, cfg, model_cfg, step, best_val, extra=None):
    checkpoint = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": cfg,
        "model_config": model_cfg.__dict__,
        "step": step,
        "best_val": best_val,
        "extra": extra or {}
    }
    torch.save(checkpoint, path)

def sample_generation(model, tokenizer, prompt, device, temperature, top_k, max_new_tokens=120):
    model.eval()
    ids = tokenizer.encode(prompt, add_bos=True)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        y = model.generate(x, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    model.train()
    return tokenizer.decode(y[0].tolist())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_json(args.config)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    os.makedirs(cfg["logs_dir"], exist_ok=True)
    set_seed(cfg["seed"])

    device = cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    train_data = np.memmap(cfg["train_bin"], dtype=np.uint16, mode="r")
    val_data = np.memmap(cfg["val_bin"], dtype=np.uint16, mode="r")

    tok = ByteTokenizer(cfg["tokenizer_meta"])
    meta = load_json(cfg["tokenizer_meta"])
    vocab_size = int(meta["vocab_size"])

    model_cfg = GPTConfig(
        vocab_size=vocab_size,
        block_size=cfg["block_size"],
        n_layer=cfg["n_layer"],
        n_head=cfg["n_head"],
        n_embd=cfg["n_embd"],
        dropout=cfg["dropout"],
    )
    model = GPT(model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        betas=(cfg["beta1"], cfg["beta2"]),
        weight_decay=cfg["weight_decay"],
    )

    last_ckpt = os.path.join(cfg["out_dir"], "last.pt")
    start_step = 0
    best_val = float("inf")
    patience_counter = 0

    if cfg.get("resume", True) and os.path.exists(last_ckpt):
        ckpt = torch.load(last_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt.get("step", 0)) + 1
        best_val = float(ckpt.get("best_val", best_val))

    save_json(os.path.join(cfg["logs_dir"], "run_config.json"), cfg)
    print(f"Parameters: {count_parameters(model):,}")

    for step in tqdm(range(start_step, cfg["max_iters"])):
        lr = get_lr(step, cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0

        for _ in range(cfg["gradient_accumulation_steps"]):
            X, Y = get_batch(train_data, cfg["batch_size"], cfg["block_size"], device)
            _, loss = model(X, Y)
            loss = loss / cfg["gradient_accumulation_steps"]
            total_loss += loss.item()
            loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()

        if step % cfg["eval_interval"] == 0 or step == cfg["max_iters"] - 1:
            losses = estimate_loss(
                model, train_data, val_data, cfg["eval_iters"], cfg["batch_size"], cfg["block_size"], device
            )
            row = {
                "timestamp": now_iso(),
                "step": step,
                "lr": round(lr, 10),
                "train_loss": round(losses["train"], 6),
                "val_loss": round(losses["val"], 6)
            }
            append_csv(os.path.join(cfg["logs_dir"], "train_metrics.csv"), row)
            append_jsonl(os.path.join(cfg["logs_dir"], "train_metrics.jsonl"), row)
            print(f"step {step}: train {losses['train']:.4f}, val {losses['val']:.4f}")

            save_checkpoint(last_ckpt, model, optimizer, cfg, model_cfg, step, best_val, row)

            if losses["val"] < best_val:
                best_val = losses["val"]
                patience_counter = 0
                save_checkpoint(os.path.join(cfg["out_dir"], "best.pt"), model, optimizer, cfg, model_cfg, step, best_val, row)
            else:
                patience_counter += 1

            if patience_counter >= cfg.get("patience_eval_windows", 999999):
                print("Early stopping triggered.")
                break

        if step % cfg["sample_interval"] == 0 and step > start_step:
            sample = sample_generation(model, tok, cfg["sample_prompt"], device, cfg["temperature"], cfg["top_k"])
            append_jsonl(os.path.join(cfg["logs_dir"], "samples.jsonl"), {"timestamp": now_iso(), "step": step, "sample": sample})

    print("Training done.")

if __name__ == "__main__":
    main()
