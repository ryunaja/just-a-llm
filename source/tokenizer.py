import json
import os


def merge(ids: list[int], pair: tuple, new_id: int) -> list[int]:
    out: list = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def token_pair_generator(text: str, times: int = 1) -> dict[int, tuple[int, int]]:
    tokens = text.encode("utf-8")
    tokens = [token for token in tokens]
    out: dict[int, tuple[int, int]] = {}
    for i in range(times):
        pairs: dict[tuple[int, int], int] = {}
        for j in range(len(tokens) - 1):
            pair = (tokens[j], tokens[j + 1])
            if pair in pairs:
                pairs[pair] += 1
            else:
                pairs[pair] = 1
        best = max(pairs.values())
        most_common_pair = min([p for p in pairs if pairs[p] == best], key=sorted)
        new_id = 256 + i
        out[new_id] = most_common_pair
        tokens = merge(tokens, most_common_pair, new_id)
    return out


def save_tokenizer(mapping, path):
    if not os.path.exists(os.path.dirname(path)):
        os.makedirs(os.path.dirname(path))
    with open(path, "w+") as f:
        json.dump({str(k): list(v) for k, v in mapping.items()}, f, indent=2)


def load_tokenizer(path):
    with open(path) as f:
        raw = json.load(f)
    return {int(k): tuple(v) for k, v in raw.items()}


class Tokenizer:
    mapping:dict[int, tuple[int, int]]
    def __init__(self, mapping:dict[int, tuple[int, int]] | None=None) -> None:
        if mapping is None:
            mapping = {}
        self.mapping = mapping

    @classmethod
    def load(cls, path):
        return cls(load_tokenizer(path))

    def encode(self, text: str) -> list[int]:
        tokens = text.encode("utf-8")
        out = list(tokens)
        for new_id, pair in self.mapping.items():
            out = merge(out, pair, new_id)
        return out

    def decode(self, tokens: list[int]) -> str:
        out = list(tokens)
        i = 0
        while i < len(out):
            if out[i] in self.mapping:
                out[i:i + 1] = self.mapping[out[i]]
            else:
                i += 1
        return bytes(out).decode("utf-8", errors="replace")

    @property
    def vocab_size(self): return 256 + len(self.mapping)
