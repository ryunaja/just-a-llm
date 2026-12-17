import sys
from pathlib import Path

import torch

from source import devices
from source.manifest import read_json
from source.model import GPT
from source.tokenizer import Tokenizer


def load_run(run_dir, which="best", device: torch.device | None = None):
    device = devices.resolve() if device is None else device
    """Rebuild a model from a run directory: config.json names the tokenizer and the shapes."""
    run_dir = Path(run_dir)
    config_path = run_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"{config_path} is missing; a run directory must hold a config snapshot")
    run_config = read_json(config_path)

    checkpoint = run_dir / f"ckpt_{which}.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"{checkpoint} is missing; pick --ckpt best or last")

    tokenizer_dir = Path(run_config["tokenizer"]["path"])
    tok = Tokenizer.load(tokenizer_dir / run_config["tokenizer"]["merges_file"])
    model_cfg = run_config["model"]
    if tok.vocab_size != model_cfg["vocab_size"]:
        raise ValueError(
            f"{tokenizer_dir} now has {tok.vocab_size} tokens but this run used {model_cfg['vocab_size']}; "
            "the tokenizer was rebuilt, run verify to see what changed"
        )

    model = GPT(model_cfg["vocab_size"], model_cfg["block_size"], model_cfg["d_model"], model_cfg["n_head"], model_cfg["n_layers"])
    try:
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    except RuntimeError as error:
        raise ValueError(f"{checkpoint} does not match the shapes in {config_path}: {error}") from error
    return model.to(device).eval(), tok, run_config


def sample(model, tok, prompt, max_tokens, temperature, device):
    """Continue prompt with max_tokens sampled ids and return the decoded text."""
    ids = tok.encode(prompt)
    if not ids:
        raise ValueError("the prompt encoded to zero tokens")
    if len(ids) > model.block_size:
        print(f"note: prompt is {len(ids)} tokens, only the last {model.block_size} are used", file=sys.stderr)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_tokens, temperature=temperature)
    return tok.decode(out[0].tolist())
