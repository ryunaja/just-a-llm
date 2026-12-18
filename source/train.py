import json
import shutil
import signal
import time
from pathlib import Path

import torch

from source import devices
from source.data import get_batch, load_tokenized, split
from source.manifest import write_json
from source.model import GPT

STATE_FILE = "train_state.pt"

SUMMARY_TEMPLATE = """# Run {name}

Every choice this run made is in config.json, one line per eval is in log.jsonl,
weights are ckpt_best.pt (lowest val) and ckpt_last.pt, and train_state.pt holds
the optimizer/RNG state that --resume needs. ckpt_last.pt and train_state.pt are
rewritten every --ckpt-every steps and whenever this run stops, interrupted too.

log.jsonl mixes two kinds of line: eval lines carry step/train/val, event lines
carry an "event" key - resumed, stopped (with the signal that fired) and done.

## Predictions written before the results, results after

"""


def _interrupt(signum, _frame):
    """A plain kill should save and say who did it, not vanish."""
    raise KeyboardInterrupt(signal.Signals(signum).name)


def _log_event(log, payload) -> None:
    log.write(json.dumps(payload) + "\n")
    log.flush()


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


def save_train_state(run_dir, optimizer, step, best_val, device) -> None:
    """Everything needed to continue exactly where this run stopped."""
    state = {
        "optimizer": optimizer.state_dict(),
        "step": step,
        "best_val": best_val,
        "device": str(device),
        "rng": torch.get_rng_state(),
        "torch": str(torch.__version__),  # plain str: torch.load keeps weights_only=True
    }
    if device.type == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state_all()
    elif device.type == "mps":
        state["mps_rng"] = torch.mps.get_rng_state()
    torch.save(state, Path(run_dir) / STATE_FILE)


def save_checkpoint(run_dir, model, optimizer, step, best_val, device) -> None:
    """A point --resume can continue from: the weights and the state that produced them."""
    torch.save(model.state_dict(), Path(run_dir) / "ckpt_last.pt")
    save_train_state(run_dir, optimizer, step, best_val, device)


def restore(resume, model, optimizer, device) -> None:
    """Put a fresh model and optimizer into the state the parent run stopped in."""
    model.load_state_dict(torch.load(resume["checkpoint"], map_location=device))
    state = resume["state"]
    if state is None:
        if not resume.get("state_reason_shown"):
            reason = resume.get("state_reason") or "the parent run has no train_state.pt"
            print(f"note: {reason}; continuing its weights with a fresh optimizer")
        return
    optimizer.load_state_dict(state["optimizer"])
    if state.get("device") != str(device):
        print(f"note: the parent ran on {state.get('device')}, resuming on {device}; the RNG stream restarts")
        return
    torch.set_rng_state(state["rng"].cpu())
    if device.type == "cuda" and state.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda_rng"]])
    elif device.type == "mps" and state.get("mps_rng") is not None:
        torch.mps.set_rng_state(state["mps_rng"].cpu())


def train(run_config, run_dir, device=None, resume=None):
    """Write the config snapshot first, then train and log. Returns the summary numbers."""
    device = devices.resolve() if device is None else device
    run_dir = Path(run_dir)
    model_cfg = run_config["model"]
    train_cfg = run_config["training"]

    write_json(run_dir / "config.json", run_config)
    summary = run_dir / "summary.md"
    if not summary.exists():
        header = SUMMARY_TEMPLATE.format(name=run_dir.name)
        if resume is not None:
            header += f"Continued from {resume['parent_dir']} at step {resume['start_step']}.\n\n"
        summary.write_text(header, encoding="utf-8")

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

    start_step = 0
    best_val = float("inf")
    carried = []
    if resume is not None:
        restore(resume, model, optimizer, device)
        start_step = resume["start_step"]
        best_val = resume["best_val"]
        carried = resume["log_lines"] or []
        # the inherited best_val must have a file behind it, otherwise this run vouches for
        # a number no checkpoint in it can reproduce
        parent_best = resume["parent_dir"] / "ckpt_best.pt"
        if parent_best.exists():
            shutil.copyfile(parent_best, run_dir / "ckpt_best.pt")

    first_step = start_step
    last_step = start_step + train_cfg["steps"]
    ckpt_every = train_cfg.get("ckpt_every") or 0
    completed = first_step
    interrupted = False
    stopped_by = None
    started = time.time()

    try:
        signal.signal(signal.SIGTERM, _interrupt)
    except ValueError:
        pass  # not the main thread; SIGINT is still handled below

    with (run_dir / "log.jsonl").open("a", encoding="utf-8") as log:
        for line in carried:
            log.write(line + "\n")
        log.flush()
        if resume is not None:
            _log_event(log, {"event": "resumed", "from": resume["parent_dir"].name, "checkpoint": resume["checkpoint"].name, "step": start_step})

        try:
            for step in range(first_step, last_step):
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
                completed = step + 1

                if ckpt_every and completed % ckpt_every == 0 and completed < last_step:
                    save_checkpoint(run_dir, model, optimizer, completed, best_val, device)
                    print(f"step {completed:5d} | saved ckpt_last.pt and train_state.pt", flush=True)
        except KeyboardInterrupt as interrupt:
            interrupted = True
            stopped_by = str(interrupt) or "SIGINT"
            print(f"\ninterrupted by {stopped_by} at step {completed}; saving ckpt_last.pt and train_state.pt", flush=True)
            _log_event(log, {"event": "stopped", "signal": stopped_by, "step": completed, "planned": last_step})
        else:
            _log_event(log, {"event": "done", "step": completed})

    save_checkpoint(run_dir, model, optimizer, completed, best_val, device)
    return {
        "best_val": round(best_val, 4),
        "seconds": round(time.time() - started, 1),
        "steps": (first_step, completed),
        "interrupted": interrupted,
        "signal": stopped_by,
    }
