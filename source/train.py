import json
import time
from pathlib import Path

import torch

from source.data import get_batch, load_tokenized, split
from source.manifest import write_json
from source.model import GPT

SUMMARY_TEMPLATE = """# Run {name}

Every choice this run made is in config.json, one line per eval is in log.jsonl,
weights are ckpt_best.pt (lowest val) and ckpt_last.pt.

## Predictions written before the results, results after

"""


def estimate_loss(model, data, block_size, batch_size, device, batches) -> float:
    """Mean loss over a fixed batch set, so the train and val curves stay comparable."""
    generator = torch.Generator().manual_seed(1234)
    model.eval()
    total = 0.0
    with torch.no_grad():
        for _ in range(batches):
            x, y = get_batch(data, block_size, batch_size, device, generator)
            _, loss = model(x, y)
            total += loss.item()
    model.train()
    return total / batches


def train(run_config, run_dir, device):
    """Write the config snapshot first, then train and log. Returns the summary numbers."""
    run_dir = Path(run_dir)
    model_cfg = run_config["model"]
    train_cfg = run_config["training"]

    write_json(run_dir / "config.json", run_config)
    summary = run_dir / "summary.md"
    if not summary.exists():
        summary.write_text(SUMMARY_TEMPLATE.format(name=run_dir.name), encoding="utf-8")

    torch.manual_seed(train_cfg["seed"])
    ids = load_tokenized(run_config["data"]["path"])
    train_ids, val_ids = split(ids, run_config["data"]["split"])

    model = GPT(
        model_cfg["vocab_size"],
        model_cfg["block_size"],
        model_cfg["d_model"],
        model_cfg["n_head"],
        model_cfg["n_layers"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"])

    best_val = float("inf")
    started = time.time()
    with (run_dir / "log.jsonl").open("a", encoding="utf-8") as log:
        for step in range(train_cfg["steps"]):
            if step % train_cfg["eval_every"] == 0:
                train_loss = estimate_loss(model, train_ids, model_cfg["block_size"], train_cfg["batch_size"], device, train_cfg["eval_batches"])
                val_loss = estimate_loss(model, val_ids, model_cfg["block_size"], train_cfg["batch_size"], device, train_cfg["eval_batches"])
                log.write(json.dumps({"step": step, "train": round(train_loss, 4), "val": round(val_loss, 4)}) + "\n")
                log.flush()
                marker = ""
                if val_loss < best_val:
                    best_val = val_loss
                    torch.save(model.state_dict(), run_dir / "ckpt_best.pt")
                    marker = "  <- best"
                print(f"step {step:5d} | train {train_loss:.3f} | val {val_loss:.3f} | {time.time() - started:5.0f}s{marker}", flush=True)

            x, y = get_batch(train_ids, model_cfg["block_size"], train_cfg["batch_size"], device)
            _, loss = model(x, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    torch.save(model.state_dict(), run_dir / "ckpt_last.pt")
    return {"best_val": round(best_val, 4), "seconds": round(time.time() - started, 1)}
