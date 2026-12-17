"""Single door for this project: one subcommand per verb.

    python -m main tokenize --corpus data/corpora/text.md --merges 270 --out artifacts/tokenizers/v3
    python -m main train    --tokenizer v1 --steps 2000 --batch 32
    python -m main generate --run artifacts/runs/2026-12-18-a --prompt "The room " --max-tokens 150
    python -m main verify   --tokenizer v1

Artifacts are immutable and versioned: a version is never rewritten in place, and
every derived file carries a manifest naming its inputs by sha256. Names, not paths,
are what the commands take; this file resolves names through those manifests.

Run it with the project venv: .venv/bin/python -m main ... (from the repo root), or
point at the file from anywhere: .venv/bin/python /path/to/just-a-llm/main.py ...
"""

import argparse
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
TOKENIZERS = Path("artifacts/tokenizers")
RUNS = Path("artifacts/runs")
TOKENIZED = Path("data/tokenized")
MERGES_FILE = "merges.json"
MANIFEST_FILE = "meta.json"
REBUILD_PREFIX_CHARS = 4096
RUN_KEYS = ("tokenizer", "data", "model", "training")

try:
    import torch
except ImportError:  # torch lives in the venv only, /usr/bin/python cannot see it
    sys.exit(
        f"error: {sys.executable} has no torch installed.\n"
        f"       use the venv:     {REPO_ROOT}/.venv/bin/python -m main ...\n"
        f"       or activate it:   source {REPO_ROOT}/.venv/bin/activate"
    )

from source import config
from source.data import encode_corpus, load_tokenized, save_tokenized
from source.generate import load_run, sample
from source.manifest import now, read_json, sha256_file, write_json
from source.tokenizer import Tokenizer, save_tokenizer, token_pair_generator
from source.train import train


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def positive_float(text):
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be greater than 0, got {value}")
    return value


def build_parser():
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Byte-level BPE, GPT training and sampling: tokenize, train, generate, verify.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "layout\n"
            "  artifacts/tokenizers/<version>/merges.json + meta.json\n"
            "  artifacts/runs/<date>-<letter>/config.json, log.jsonl, ckpt_best.pt, ckpt_last.pt, summary.md\n"
            "  data/corpora/<text>.md, data/tokenized/<version>.npz + <version>.meta.json"
        ),
    )
    commands = parser.add_subparsers(dest="command", metavar="{tokenize,train,generate,verify}")

    tokenize = commands.add_parser("tokenize", help="learn a tokenizer and cache its tokenized corpus")
    tokenize.add_argument("--corpus", required=True, help="raw text file, e.g. data/corpora/text.md")
    tokenize.add_argument("--merges", type=positive_int, default=1000, help="merges to learn (default: 1000)")
    tokenize.add_argument("--out", required=True, help="new artifact folder, e.g. artifacts/tokenizers/v3")

    train_cmd = commands.add_parser("train", help="train a run and write artifacts/runs/<name>/")
    train_cmd.add_argument("--tokenizer", required=True, help="tokenizer version, e.g. v1")
    train_cmd.add_argument("--corpus", default=None, help="assert which corpus the cache came from (default: read it from the cache manifest)")
    train_cmd.add_argument("--run", default=None, help="run folder name (default: <today>-<letter>)")
    train_cmd.add_argument("--steps", type=positive_int, default=config.steps)
    train_cmd.add_argument("--batch", type=positive_int, default=config.batch_size)
    train_cmd.add_argument("--lr", type=positive_float, default=config.lr)
    train_cmd.add_argument("--seed", type=int, default=config.seed)
    train_cmd.add_argument("--eval-every", type=positive_int, default=config.eval_every)
    train_cmd.add_argument("--eval-batches", type=positive_int, default=config.eval_batches)
    train_cmd.add_argument("--split", type=positive_float, default=config.split_ratio, help="training share of the tokens (default: 0.9)")
    train_cmd.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")

    generate = commands.add_parser("generate", help="sample from a run directory")
    generate.add_argument("--run", required=True, help="run folder, e.g. artifacts/runs/2026-12-18-a")
    generate.add_argument("--ckpt", choices=("auto", "best", "last"), default="auto", help="auto: best if the run has one, else last")
    generate.add_argument("--prompt", default="The ")
    generate.add_argument("--max-tokens", type=positive_int, default=150)
    generate.add_argument("--temperature", type=positive_float, default=0.8, help="must be > 0 (default: 0.8)")
    generate.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")

    verify = commands.add_parser("verify", help="check manifests and rebuild artifacts from their inputs")
    verify.add_argument("--tokenizer", default=None, help="verify one tokenizer version (default: all)")
    verify.add_argument("--run", default=None, help="verify one run folder (default: all)")
    verify.add_argument("--full", action="store_true", help=f"re-tokenize the whole corpus instead of the first {REBUILD_PREFIX_CHARS} characters")
    return parser


def tokenizer_dir(name):
    return TOKENIZERS / name


def run_dir(name):
    return RUNS / name


def available_tokenizers():
    if not TOKENIZERS.exists():
        return []
    return sorted(p.name for p in TOKENIZERS.iterdir() if (p / MANIFEST_FILE).exists())


def available_runs():
    if not RUNS.exists():
        return []
    return sorted(p.name for p in RUNS.iterdir() if (p / "config.json").exists())


def next_version():
    index = 1
    while tokenizer_dir(f"v{index}").exists():
        index += 1
    return f"v{index}"


def next_run_name():
    today = date.today().isoformat()
    for letter in "abcdefghijklmnopqrstuvwxyz":
        if not run_dir(f"{today}-{letter}").exists():
            return f"{today}-{letter}"
    sys.exit("error: 26 runs already exist for today; pass --run with a name of your own")


def resolve_device(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        sys.exit("error: --device cuda was requested but torch.cuda.is_available() is False")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def enter_repo_root():
    """Artifact paths are relative, so pin them to the repo instead of the caller's cwd."""
    if Path.cwd() != REPO_ROOT:
        print(f"note: running from {Path.cwd()}, using {REPO_ROOT} for artifacts and data")
        os.chdir(REPO_ROOT)


def refuse_existing(path, hint):
    if path.exists():
        sys.exit(f"error: {path} already exists; artifacts are immutable, {hint}")


def check_tokenizer(name):
    """Resolve a tokenizer version through its manifest. Returns (dir, manifest) or exits."""
    folder = tokenizer_dir(name)
    manifest_path = folder / MANIFEST_FILE
    if not manifest_path.exists():
        known = ", ".join(available_tokenizers()) or "none yet"
        sys.exit(
            f"error: no tokenizer '{name}' ({manifest_path} is missing).\n"
            f"       known: {known}\n"
            f"       build one: python -m main tokenize --corpus data/corpora/<text>.md --merges 1000 --out {folder}"
        )
    meta = read_json(manifest_path)
    merges_path = folder / meta["merges_file"]
    if not merges_path.exists():
        sys.exit(f"error: {manifest_path} names {meta['merges_file']}, which is not there; run verify --tokenizer {name}")
    actual = sha256_file(merges_path)
    if actual != meta["merges_sha256"]:
        sys.exit(
            f"error: {merges_path} does not match its manifest\n"
            f"       manifest {meta['merges_sha256'][:12]}...  on disk {actual[:12]}...\n"
            f"       the tokenizer was edited in place; artifacts are immutable, mint a new version"
        )
    return folder, meta


def check_cache(name, meta):
    """Resolve the tokenized cache for a tokenizer, screaming if it is stale."""
    npz_path = TOKENIZED / f"{name}.npz"
    meta_path = TOKENIZED / f"{name}.meta.json"
    if not npz_path.exists() or not meta_path.exists():
        sys.exit(
            f"error: tokenizer {name} has no tokenized corpus ({npz_path})\n"
            f"       rebuild it: python -m main tokenize --corpus data/corpora/<text>.md "
            f"--merges {meta['merges']} --out {tokenizer_dir(next_version())}"
        )
    cache_meta = read_json(meta_path)
    if cache_meta.get("tokenizer_sha256") != meta["merges_sha256"]:
        sys.exit(
            f"error: stale tokenized data: {meta_path} was built with tokenizer sha {str(cache_meta.get('tokenizer_sha256'))[:12]}... "
            f"but {name} is now {meta['merges_sha256'][:12]}..."
        )
    return npz_path, meta_path, cache_meta


def run_tokenize(args):
    corpus = Path(args.corpus)
    if not corpus.exists():
        sys.exit(f"error: corpus {corpus} does not exist")
    out = Path(args.out)
    refuse_existing(out, f"mint a new version instead (next free: {out.parent / next_version()})")
    npz_path = TOKENIZED / f"{out.name}.npz"
    meta_path = TOKENIZED / f"{out.name}.meta.json"
    refuse_existing(npz_path, f"mint a new tokenizer version instead (next free: {out.parent / next_version()})")

    text = corpus.read_text(encoding="utf-8")
    corpus_sha = sha256_file(corpus)
    print(f"learning {args.merges} merges from {corpus} ({len(text)} characters)")
    mapping = token_pair_generator(text, args.merges)
    out.mkdir(parents=True, exist_ok=True)
    save_tokenizer(mapping, out / MERGES_FILE)
    vocab_size = 256 + len(mapping)
    write_json(
        out / MANIFEST_FILE,
        {
            "kind": "tokenizer",
            "version": out.name,
            "created": now(),
            "merges": len(mapping),
            "merges_file": MERGES_FILE,
            "merges_sha256": sha256_file(out / MERGES_FILE),
            "vocab_size": vocab_size,
            "corpus": str(corpus),
            "corpus_sha256": corpus_sha,
            "corpus_characters": len(text),
        },
    )
    print(f"saved {out / MERGES_FILE}, {vocab_size} tokens total")

    print(f"tokenizing the corpus with {out.name}")
    ids = encode_corpus(corpus, out / MERGES_FILE)
    save_tokenized(ids, npz_path)
    write_json(
        meta_path,
        {
            "kind": "tokenized",
            "created": now(),
            "tokenizer": out.name,
            "tokenizer_path": str(out),
            "tokenizer_sha256": read_json(out / MANIFEST_FILE)["merges_sha256"],
            "corpus": str(corpus),
            "corpus_sha256": corpus_sha,
            "n_tokens": len(ids),
            "max_id": int(ids.max()),
        },
    )
    print(f"saved {npz_path} ({len(ids)} tokens, max id {int(ids.max())})")


def run_train(args):
    folder, meta = check_tokenizer(args.tokenizer)
    npz_path, meta_path, cache_meta = check_cache(args.tokenizer, meta)

    corpus = Path(args.corpus) if args.corpus is not None else Path(cache_meta["corpus"])
    if not corpus.exists():
        sys.exit(f"error: corpus {corpus} does not exist")
    if sha256_file(corpus) != cache_meta["corpus_sha256"]:
        sys.exit(
            f"error: stale tokenized data: {corpus} has changed since {meta_path} was written\n"
            f"       rebuild it: python -m main tokenize --corpus {corpus} "
            f"--merges {meta['merges']} --out {tokenizer_dir(next_version())}"
        )
    if not 0 < args.split < 1:
        sys.exit(f"error: --split must be between 0 and 1, got {args.split}")

    name = args.run if args.run is not None else next_run_name()
    folder = run_dir(name)
    refuse_existing(folder, "runs are immutable, pick another --run name")

    device = resolve_device(args.device)
    run_config = {
        "created": now(),
        "argv": ["python -m main"] + sys.argv[1:],
        "tokenizer": {
            "name": args.tokenizer,
            "path": str(tokenizer_dir(args.tokenizer)),
            "merges_file": MERGES_FILE,
            "merges_sha256": meta["merges_sha256"],
            "vocab_size": meta["vocab_size"],
        },
        "data": {
            "path": str(npz_path),
            "sha256": sha256_file(npz_path),
            "corpus": str(corpus),
            "corpus_sha256": cache_meta["corpus_sha256"],
            "n_tokens": cache_meta["n_tokens"],
            "split": args.split,
        },
        "model": {
            "vocab_size": meta["vocab_size"],
            "block_size": config.block_size,
            "d_model": config.d_model,
            "n_head": config.n_head,
            "n_layers": config.n_layers,
        },
        "training": {
            "steps": args.steps,
            "batch_size": args.batch,
            "lr": args.lr,
            "seed": args.seed,
            "eval_every": args.eval_every,
            "eval_batches": args.eval_batches,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "torch": torch.__version__,
        },
    }

    print(f"run:        {folder}")
    print(f"tokenizer:  {args.tokenizer} ({meta['vocab_size']} tokens, {str(meta['merges_sha256'])[:12]}...)")
    print(f"corpus:     {corpus} ({cache_meta['n_tokens']} tokens, {str(cache_meta['corpus_sha256'])[:12]}...)")
    print(f"model:      {run_config['model']}")
    print(f"training:   {args.steps} steps, batch {args.batch}, lr {args.lr}, seed {args.seed}, on {device}")
    result = train(run_config, folder, device)
    print(f"done: {folder} | best val {result['best_val']} in {result['seconds']}s | ckpt_best.pt, ckpt_last.pt, log.jsonl")


def resolve_checkpoint(folder, requested):
    if requested != "auto":
        return requested
    return "best" if (folder / "ckpt_best.pt").exists() else "last"


def run_generate(args):
    folder = Path(args.run)
    device = resolve_device(args.device)
    which = resolve_checkpoint(folder, args.ckpt)
    try:
        model, tok, run_config = load_run(folder, which, device)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"error: {error}")
    print(f"run {folder.name} | tokenizer {run_config['tokenizer']['name']} | ckpt_{which}.pt", file=sys.stderr)
    print(sample(model, tok, args.prompt, args.max_tokens, args.temperature, device))


def verify_tokenizer(name, full=False):
    problems = []
    notes = []
    folder = tokenizer_dir(name)
    manifest_path = folder / MANIFEST_FILE
    if not manifest_path.exists():
        return [f"{folder}: {MANIFEST_FILE} is missing"], notes
    meta = read_json(manifest_path)

    merges_path = folder / meta.get("merges_file", MERGES_FILE)
    if not merges_path.exists():
        problems.append(f"{merges_path}: missing")
    elif sha256_file(merges_path) != meta.get("merges_sha256"):
        problems.append(f"{merges_path}: sha256 does not match {MANIFEST_FILE}")

    corpus = Path(meta.get("corpus", ""))
    if not corpus.exists():
        problems.append(f"{corpus}: corpus named in {manifest_path} is missing")
    elif sha256_file(corpus) != meta.get("corpus_sha256"):
        problems.append(f"{corpus}: sha256 changed since {meta.get('created')}")

    npz_path = TOKENIZED / f"{name}.npz"
    meta_path = TOKENIZED / f"{name}.meta.json"
    ids = None
    if not npz_path.exists() or not meta_path.exists():
        problems.append(f"{npz_path}: tokenized cache is missing")
    else:
        cache_meta = read_json(meta_path)
        ids = load_tokenized(npz_path)
        if cache_meta.get("tokenizer_sha256") != meta.get("merges_sha256"):
            problems.append(f"{meta_path}: built with a different tokenizer build")
        if cache_meta.get("corpus_sha256") != meta.get("corpus_sha256"):
            problems.append(f"{meta_path}: built from a different corpus")
        if cache_meta.get("n_tokens") != len(ids):
            problems.append(f"{meta_path}: says {cache_meta.get('n_tokens')} tokens, archive holds {len(ids)}")
        if cache_meta.get("max_id") != int(ids.max()):
            problems.append(f"{meta_path}: says max id {cache_meta.get('max_id')}, archive holds {int(ids.max())}")

    if corpus.exists() and merges_path.exists() and ids is not None:
        text = corpus.read_text(encoding="utf-8")
        if not full:
            text = text[:REBUILD_PREFIX_CHARS]
            notes.append(f"re-tokenized the first {REBUILD_PREFIX_CHARS} characters of {corpus}")
        tok = Tokenizer.load(merges_path)
        rebuilt = np.array(tok.encode(text), dtype=ids.dtype)
        on_disk = ids[: len(rebuilt)]
        if len(rebuilt) != len(on_disk) or not (rebuilt == on_disk).all():
            mismatch = next((i for i, (a, b) in enumerate(zip(rebuilt, on_disk)) if a != b), None)
            problems.append(f"{npz_path}: rebuilt ids differ from disk (first difference at position {mismatch})")
    return problems, notes


def verify_run(name):
    problems = []
    notes = []
    folder = run_dir(name)
    config_path = folder / "config.json"
    if not config_path.exists():
        return [f"{config_path}: missing"], notes
    run_config = read_json(config_path)
    missing = [key for key in RUN_KEYS if key not in run_config]
    if missing:
        return [f"{config_path}: missing keys {', '.join(missing)}"], notes

    tokenizer_folder = Path(run_config["tokenizer"]["path"])
    manifest_path = tokenizer_folder / MANIFEST_FILE
    if not manifest_path.exists():
        problems.append(f"{manifest_path}: tokenizer this run used is gone")
    elif read_json(manifest_path).get("merges_sha256") != run_config["tokenizer"]["merges_sha256"]:
        problems.append(f"{tokenizer_folder}: tokenizer changed since this run (sha256 mismatch)")

    npz_path = Path(run_config["data"]["path"])
    if not npz_path.exists():
        problems.append(f"{npz_path}: tokenized data this run used is gone")
    elif sha256_file(npz_path) != run_config["data"]["sha256"]:
        problems.append(f"{npz_path}: sha256 does not match what this run recorded")

    model_cfg = run_config["model"]
    for which in ("best", "last"):
        checkpoint = folder / f"ckpt_{which}.pt"
        if not checkpoint.exists():
            if which == "best" and "migrated" in run_config:
                notes.append(f"{checkpoint}: migrated run, only ckpt_last.pt exists")
            else:
                problems.append(f"{checkpoint}: missing")
            continue
        state = torch.load(checkpoint, map_location="cpu")
        vocab, d_model = state["token_embedding_table.weight"].shape
        block_size = state["position_embedding_table.weight"].shape[0]
        layers = len({key.split(".")[1] for key in state if key.startswith("blocks.")})
        for label, found, wanted in (
            ("vocab_size", vocab, model_cfg["vocab_size"]),
            ("d_model", d_model, model_cfg["d_model"]),
            ("block_size", block_size, model_cfg["block_size"]),
            ("n_layers", layers, model_cfg["n_layers"]),
        ):
            if found != wanted:
                problems.append(f"{checkpoint}: {label} is {found}, config.json says {wanted}")
    return problems, notes


def run_verify(args):
    failures = 0
    checked = 0

    if args.tokenizer:
        tokenizers, runs = [args.tokenizer], ([args.run] if args.run else [])
    elif args.run:
        tokenizers, runs = [], [args.run]
    else:
        tokenizers, runs = available_tokenizers(), available_runs()

    for name in tokenizers:
        checked += 1
        problems, notes = verify_tokenizer(name, args.full)
        label = f"tokenizer {name}"
        if problems:
            failures += 1
            print(f"FAIL {label}")
            for problem in problems:
                print(f"     {problem}")
        else:
            print(f"ok   {label}")
        for note in notes:
            print(f"     {note}")

    for name in runs:
        checked += 1
        problems, notes = verify_run(name)
        label = f"run {name}"
        if problems:
            failures += 1
            print(f"FAIL {label}")
            for problem in problems:
                print(f"     {problem}")
        else:
            print(f"ok   {label}")
        for note in notes:
            print(f"     {note}")

    if checked == 0:
        sys.exit("error: nothing to verify; use tokenize and train first")
    print(f"{checked - failures}/{checked} artifacts verified")
    if failures:
        sys.exit(1)


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return
    enter_repo_root()
    {"tokenize": run_tokenize, "train": run_train, "generate": run_generate, "verify": run_verify}[args.command](args)


if __name__ == "__main__":
    main()
