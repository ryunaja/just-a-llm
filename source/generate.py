import argparse

import torch

from source.config import block_size, d_model, n_head, n_layers
from source.model import GPT
from source.tokenizer import Tokenizer

TOKENIZER_PATH = "artifacts/tokenizer/v1/merges.json"
MODEL_PATH = "artifacts/model/v1/model.pt"


def load_model(device):
    tok = Tokenizer.load(TOKENIZER_PATH)
    model = GPT(tok.vocab_size, block_size, d_model, n_head, n_layers)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    return model.to(device).eval(), tok


def parse_args():
    parser = argparse.ArgumentParser(description="Sample a continuation from a trained checkpoint.")
    parser.add_argument("--prompt", default="The ")
    parser.add_argument("--max-tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    model, tok = load_model(device)
    ids = tok.encode(args.prompt)
    if not ids:
        raise SystemExit("prompt encoded to zero tokens")
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, args.max_tokens, temperature=args.temperature)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
