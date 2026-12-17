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
import json
import math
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

from source import config, devices
from source.data import encode_corpus, load_tokenized, save_tokenized
from source.generate import load_run, sample
from source.manifest import now, read_json, sha256_file, write_json
from source.tokenizer import Tokenizer, save_tokenizer, token_pair_generator
from source.train import STATE_FILE, train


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
            "  artifacts/runs/<date>-<letter>/config.json, log.jsonl, ckpt_best.pt, ckpt_last.pt, train_state.pt, summary.md\n"
            "  data/corpora/<text>.md, data/tokenized/<version>.npz + <version>.meta.json"
        ),
    )
    commands = parser.add_subparsers(dest="command", metavar="{tokenize,train,generate,verify}")

    tokenize = commands.add_parser("tokenize", help="learn a tokenizer and cache its tokenized corpus")
    tokenize.add_argument("--corpus", required=True, help="raw text file, e.g. data/corpora/text.md")
    tokenize.add_argument("--merges", type=positive_int, default=1000, help="merges to learn (default: 1000)")
    tokenize.add_argument("--out", required=True, help="new artifact folder, e.g. artifacts/tokenizers/v3")

    train_cmd = commands.add_parser("train", help="train a new run, or continue an existing one, into a fresh run folder")
    train_cmd.add_argument("--tokenizer", default=None, help="tokenizer version, e.g. v1 (inherited from --resume when resuming)")
    train_cmd.add_argument("--resume", default=None, help="continue an existing run: a run folder or a name under artifacts/runs/")
    train_cmd.add_argument("--resume-ckpt", choices=("last", "best"), default="last", help="parent checkpoint to continue from (default: last)")
    train_cmd.add_argument("--corpus", default=None, help="assert which corpus the cache came from (default: read it from the cache manifest)")
    train_cmd.add_argument("--run", default=None, help="new run folder name (default: <today>-<letter>)")
    train_cmd.add_argument("--steps", type=positive_int, default=None, help=f"steps this run performs (default: {config.steps}, or the resumed run's value)")
    train_cmd.add_argument("--batch", type=positive_int, default=None, help=f"batch size (default: {config.batch_size}, or the resumed run's value)")
    train_cmd.add_argument("--lr", type=positive_float, default=None, help=f"learning rate (default: {config.lr}, or the resumed run's value)")
    train_cmd.add_argument("--seed", type=int, default=None, help=f"seed (default: {config.seed}, or the resumed run's value)")
    train_cmd.add_argument("--eval-every", type=positive_int, default=None, help=f"eval cadence (default: {config.eval_every}, or the resumed run's value)")
    train_cmd.add_argument("--eval-batches", type=positive_int, default=None, help=f"batches per eval (default: {config.eval_batches}, or the resumed run's value)")
    train_cmd.add_argument("--ckpt-every", type=positive_int, default=None, help=f"steps between ckpt_last.pt + train_state.pt saves (default: {config.ckpt_every}, or the resumed run's value)")
    train_cmd.add_argument("--split", type=positive_float, default=None, help=f"training share of the tokens (default: {config.split_ratio}, or the resumed run's value)")
    train_cmd.add_argument("--device", choices=("auto", *devices.LADDER), default="auto", help="auto climbs cuda, xpu, mps, cpu")

    generate = commands.add_parser("generate", help="sample from a run directory")
    generate.add_argument("--run", required=True, help="run folder, e.g. artifacts/runs/2026-12-18-a")
    generate.add_argument("--ckpt", choices=("auto", "best", "last"), default="auto", help="auto: best if the run has one, else last")
    generate.add_argument("--prompt", default="The ")
    generate.add_argument("--max-tokens", type=positive_int, default=150)
    generate.add_argument("--temperature", type=positive_float, default=0.8, help="must be > 0 (default: 0.8)")
    generate.add_argument("--device", choices=("auto", *devices.LADDER), default="auto", help="auto climbs cuda, xpu, mps, cpu")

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
    try:
        return devices.resolve(requested)
    except ValueError as error:
        sys.exit(f"error: {error}")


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


def resolve_run_path(value):
    """Accept either a run folder or a bare run name under artifacts/runs/."""
    direct = Path(value)
    if (direct / "config.json").exists():
        return direct
    candidate = run_dir(value)
    if (candidate / "config.json").exists():
        return candidate
    known = ", ".join(available_runs()) or "none yet"
    sys.exit(f"error: no run at {value} ({value}/config.json or {candidate}/config.json)\n       known runs: {known}")


def collect_resume(value, requested_ckpt, device):
    """Gather what a resumed run needs, checking the parent before anything is written."""
    parent_dir = resolve_run_path(value)
    parent_config = read_json(parent_dir / "config.json")
    checkpoint = parent_dir / f"ckpt_{requested_ckpt}.pt"
    if not checkpoint.exists():
        other = "last" if requested_ckpt == "best" else "best"
        hint = f"try --resume-ckpt {other}" if (parent_dir / f"ckpt_{other}.pt").exists() else "it has no checkpoint to continue from"
        sys.exit(f"error: {checkpoint} does not exist; {hint}")

    state_file = parent_dir / STATE_FILE
    # cpu on purpose: the saved RNG tensors must stay CPU to be restorable, and the optimizer
    # state is cast onto the parameters' device by load_state_dict
    state = torch.load(state_file, map_location="cpu") if state_file.exists() else None
    log_path = parent_dir / "log.jsonl"
    log_lines = log_path.read_text(encoding="utf-8").splitlines() if log_path.exists() else []
    logged = [json.loads(line) for line in log_lines if line.strip()]

    if state is not None:
        start_step, best_val = state["step"], state["best_val"]
    else:
        # no train_state.pt: the config only records intent, a killed run never reached its
        # planned end, so trust the log as evidence and never claim more progress than that
        recorded = parent_config.get("training") or {}
        planned = (parent_config.get("resumed_from") or {}).get("step", 0) + recorded["steps"] if recorded.get("steps") else 0
        last_logged = int(logged[-1]["step"]) if logged else 0
        start_step = min(planned, last_logged + 1) if planned else last_logged + 1
        best_val = min((entry["val"] for entry in logged), default=float("inf"))
        print(
            f"note: {parent_dir.name} has no {STATE_FILE}, so its optimizer state and exact stopping step are gone; "
            f"continuing from step {start_step} with a fresh optimizer"
        )
    return {
        "parent_dir": parent_dir,
        "parent_config": parent_config,
        "checkpoint": checkpoint,
        "state_file": state_file,
        "state": state,
        "start_step": start_step,
        "best_val": best_val,
        "log_lines": log_lines,
    }


def run_train(args):
    device = resolve_device(args.device)

    resume = None
    parent_training = {}
    recorded_best = None
    tokenizer_name = args.tokenizer
    if args.resume is not None:
        resume = collect_resume(args.resume, args.resume_ckpt, device)
        parent_config = resume["parent_config"]
        parent_training = parent_config.get("training") or {}
        parent_tokenizer = parent_config["tokenizer"]["name"]
        if tokenizer_name is not None and tokenizer_name != parent_tokenizer:
            sys.exit(
                f"error: {resume['parent_dir'].name} trained with tokenizer {parent_tokenizer}, "
                f"so --tokenizer {tokenizer_name} cannot continue it"
            )
        tokenizer_name = parent_tokenizer
    elif tokenizer_name is None:
        sys.exit("error: --tokenizer is required unless you --resume a run")

    def setting(name, given, fallback):
        """An explicit flag wins, then the resumed run's own value, then the config default."""
        if given is not None:
            return given
        if parent_training.get(name) is not None:
            return parent_training[name]
        return fallback

    steps = setting("steps", args.steps, config.steps)
    batch_size = setting("batch_size", args.batch, config.batch_size)
    lr = setting("lr", args.lr, config.lr)
    seed = setting("seed", args.seed, config.seed)
    eval_every = setting("eval_every", args.eval_every, config.eval_every)
    eval_batches = setting("eval_batches", args.eval_batches, config.eval_batches)
    ckpt_every = setting("ckpt_every", args.ckpt_every, config.ckpt_every)
    split_ratio = setting("split", args.split, config.split_ratio)
    if not 0 < split_ratio < 1:
        sys.exit(f"error: --split must be between 0 and 1, got {split_ratio}")

    tokenizer_folder, meta = check_tokenizer(tokenizer_name)
    npz_path, meta_path, cache_meta = check_cache(tokenizer_name, meta)

    corpus = Path(args.corpus) if args.corpus is not None else Path(cache_meta["corpus"])
    if not corpus.exists():
        sys.exit(f"error: corpus {corpus} does not exist")
    if sha256_file(corpus) != cache_meta["corpus_sha256"]:
        sys.exit(
            f"error: stale tokenized data: {corpus} has changed since {meta_path} was written\n"
            f"       rebuild it: python -m main tokenize --corpus {corpus} "
            f"--merges {meta['merges']} --out {tokenizer_dir(next_version())}"
        )

    name = args.run if args.run is not None else next_run_name()
    if resume is not None and name == resume["parent_dir"].name:
        sys.exit(f"error: {name} is the run you are resuming; runs are immutable, pick a new --run name")
    new_dir = run_dir(name)
    refuse_existing(new_dir, "runs are immutable, pick another --run name")

    first_step = 0 if resume is None else resume["start_step"]
    run_config = {
        "created": now(),
        "argv": ["python -m main"] + sys.argv[1:],
        "tokenizer": {
            "name": tokenizer_name,
            "path": str(tokenizer_folder),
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
            "split": split_ratio,
        },
        "model": {
            "vocab_size": meta["vocab_size"],
            "block_size": config.block_size,
            "d_model": config.d_model,
            "n_head": config.n_head,
            "n_layers": config.n_layers,
        },
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "lr": lr,
            "seed": seed,
            "eval_every": eval_every,
            "eval_batches": eval_batches,
            "ckpt_every": ckpt_every,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "torch": torch.__version__,
        },
    }
    if resume is not None:
        inherited_best = resume["best_val"]
        recorded_best = round(inherited_best, 6) if math.isfinite(inherited_best) else None
        run_config["resumed_from"] = {
            "run": resume["parent_dir"].name,
            "path": str(resume["parent_dir"]),
            "config": str(resume["parent_dir"] / "config.json"),
            "checkpoint": resume["checkpoint"].name,
            "checkpoint_sha256": sha256_file(resume["checkpoint"]),
            "state": resume["state_file"].name if resume["state"] is not None else None,
            "step": resume["start_step"],
            "best_val": recorded_best,
        }

    print(f"run:        {new_dir}")
    print(f"tokenizer:  {tokenizer_name} ({meta['vocab_size']} tokens, {str(meta['merges_sha256'])[:12]}...)")
    print(f"corpus:     {corpus} ({cache_meta['n_tokens']} tokens, {str(cache_meta['corpus_sha256'])[:12]}...)")
    print(f"model:      {run_config['model']}")
    if resume is not None:
        print(f"resumed:    {resume['parent_dir']} from {resume['checkpoint'].name}, step {first_step}, best val {recorded_best if recorded_best is not None else 'none yet'}")
    print(f"training:   steps {first_step} to {first_step + steps}, batch {batch_size}, lr {lr}, seed {seed}, on {device}")
    print(f"checkpoint: ckpt_last.pt + train_state.pt every {ckpt_every} steps, and on exit even if interrupted")
    result = train(run_config, new_dir, device, resume)
    completed = result["steps"][1] - result["steps"][0]
    if result["interrupted"]:
        print(f"stopped: {new_dir} | best val {result['best_val']} | {completed} of {steps} steps done")
        print(f"continue: python -m main train --resume {new_dir.name} --steps {max(steps - completed, 1)}")
    else:
        print(
            f"done: {new_dir} | best val {result['best_val']} | steps {result['steps'][0]}..{result['steps'][1]} "
            f"in {result['seconds']}s | ckpt_best.pt, ckpt_last.pt, log.jsonl, train_state.pt"
        )


def resolve_checkpoint(folder, requested):
    if requested != "auto":
        return requested
    return "best" if (folder / "ckpt_best.pt").exists() else "last"


def run_generate(args):
    folder = resolve_run_path(args.run)
    device = resolve_device(args.device)
    which = resolve_checkpoint(folder, args.ckpt)
    try:
        model, tok, run_config = load_run(folder, which, device)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"error: {error}")
    print(f"run {folder.name} | tokenizer {run_config['tokenizer']['name']} | ckpt_{which}.pt | {device}", file=sys.stderr)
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

    resumed = run_config.get("resumed_from")
    if resumed:
        parent_config_path = Path(resumed["config"])
        if not parent_config_path.exists():
            problems.append(f"{parent_config_path}: the run this one resumed from is gone")
        elif (read_json(parent_config_path).get("tokenizer") or {}).get("merges_sha256") != run_config["tokenizer"]["merges_sha256"]:
            problems.append(f"{parent_config_path}: the parent ran with a different tokenizer")

    model_cfg = run_config["model"]
    for which in ("best", "last"):
        checkpoint = folder / f"ckpt_{which}.pt"
        if not checkpoint.exists():
            if which == "best" and "migrated" in run_config:
                notes.append(f"{checkpoint}: migrated run, only ckpt_last.pt exists")
            else:
                problems.append(f"{checkpoint}: missing")
            continue
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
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
        tokenizers, runs = [args.tokenizer], ([resolve_run_path(args.run).name] if args.run else [])
    elif args.run:
        tokenizers, runs = [], [resolve_run_path(args.run).name]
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
