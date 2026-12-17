import numpy as np
import torch

from source.tokenizer import Tokenizer


def encode_corpus(corpus_path, tokenizer_path) -> np.ndarray:
    """Tokenize a whole text file. Deterministic: the same inputs give the same ids."""
    tok = Tokenizer.load(tokenizer_path)
    with open(corpus_path, encoding="utf-8") as f:
        text = f.read()
    return np.array(tok.encode(text), dtype=np.uint16)


def save_tokenized(ids: np.ndarray, path) -> None:
    np.savez_compressed(path, ids=ids)


def load_tokenized(path) -> np.ndarray:
    with np.load(path) as archive:
        return archive["ids"]


def split(ids: np.ndarray, ratio: float = 0.9):
    """First ratio of the tokens are training data, the tail is validation data."""
    cut = int(len(ids) * ratio)
    return ids[:cut], ids[cut:]


def get_batch(data, block_size, batch_size, device, generator=None):
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)
