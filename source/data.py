import numpy as np
import torch

from source.tokenizer import Tokenizer


def build_dataset(corpus_path, tokenizer_path, split_ratio=0.9):
    tok = Tokenizer.load(tokenizer_path)
    with open(corpus_path, encoding="utf-8") as f:
        file = f.read()
    ids = tok.encode(file)
    data = np.array(ids, dtype=np.uint16)
    split = int(len(data) * split_ratio)
    return data[:split], data[split:]


def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)
