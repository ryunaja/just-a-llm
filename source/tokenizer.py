import timeit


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


def encode(text: str, mapping: dict[int, tuple[int, int]]) -> list[int]:
    tokens = text.encode("utf-8")
    out = list(tokens)
    for new_id, pair in mapping.items():
        out = merge(out, pair, new_id)
    return out


def decode(tokens: list[int], mapping: dict[int, tuple[int, int]]) -> str:
    out = list(tokens)
    i = 0
    while i < len(out):
        if out[i] in mapping:
            out[i:i + 1] = mapping[out[i]]
        else:
            i += 1
    return bytes(out).decode("utf-8", errors="replace")


def main():
    with open("test_text/text_chunk_token.md", "r", encoding="utf-8") as f:
        text_source = f.read()
    with open("test_text/text_chunk1.md", "r", encoding="utf-8") as f:
        text_general1 = f.read()
    with open("test_text/text_chunk2.md", "r", encoding="utf-8") as f:
        text_general2 = f.read()
    # mapping ration at each interation scale 200, 500, 2000, 8000
    mappings: dict[int, dict[int, tuple[int, int]]] = {}

    def timed_generate(times: int) -> None:
        mappings[times] = token_pair_generator(text_source, times)

    def mapping_ratio(text: str, mapping: dict[int, tuple[int, int]]) -> float:
        return len(text.encode("utf-8")) / len(encode(text, mapping))

    iter200 = timeit.timeit(lambda: timed_generate(200), number=1)
    iter500 = timeit.timeit(lambda: timed_generate(500), number=1)
    iter2000 = timeit.timeit(lambda: timed_generate(2000), number=1)
    iter8000 = timeit.timeit(lambda: timed_generate(8000), number=1)

    for times, mapping in mappings.items():
        ratio_source = mapping_ratio(text_source, mapping)
        ratio_general1 = mapping_ratio(text_general1, mapping)
        ratio_general2 = mapping_ratio(text_general2, mapping)
        print(
            f"Mapping ratio for {times} iterations (bytes per token) - "
            f"text_source: {ratio_source:.6f}, "
            f"text_general1: {ratio_general1:.6f}, "
            f"text_general2: {ratio_general2:.6f}"
        )

    print(f"Time taken for 200 iterations: {iter200:.6f} seconds")
    print(f"Time taken for 500 iterations: {iter500:.6f} seconds")
    print(f"Time taken for 2000 iterations: {iter2000:.6f} seconds")
    print(f"Time taken for 8000 iterations: {iter8000:.6f} seconds")



if __name__ == "__main__":
    main()
