import os

import torch

from source.config import *
from source.data import build_dataset, get_batch
from source.model import GPT
from source.tokenizer import Tokenizer


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.load("artifacts/tokenizer/v1/merges.json")
    train_data, test_data = build_dataset("test_text/text_chunk_token.md", "artifacts/tokenizer/v1/merges.json", split_ratio=0.9)
    model = GPT(tok.vocab_size, block_size, d_model, n_head, n_layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for step in range(n_steps):
        x, y = get_batch(train_data, block_size, batch_size, device)
        logits, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 50 == 0:
            tx, ty = get_batch(test_data, block_size, batch_size, device)
            test_logits, test_loss = model(tx, ty)
            print("=======================")
            print(f"Step {step}")
            print(f"training loss = {loss.item()}, test loss = {test_loss.item()}")
            print("=======================")

    os.makedirs("artifacts/model/v1", exist_ok=True)
    with open("artifacts/model/v1/model.pt", "wb") as f:
        torch.save(model.state_dict(), f)
