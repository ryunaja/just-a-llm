"""Plot loss curves from run logs. Read-only: nothing here writes into a run directory."""

import json
import math
import sys
from pathlib import Path


def read_log(run_dir):
    """Return (eval lines, event lines) from a run's log.jsonl."""
    log_path = Path(run_dir) / "log.jsonl"
    if not log_path.exists():
        return [], []
    evals, events = [], []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if "val" in entry:
            evals.append(entry)
        elif "event" in entry:
            events.append(entry)
    return evals, events


def read_config(run_dir):
    config_path = Path(run_dir) / "config.json"
    if not config_path.exists():
        return {}
    return json.loads(config_path.read_text(encoding="utf-8"))


# Horizontal reference lines get their own colours from this palette, so two references
# never look identical and none of them is mistaken for a run curve (runs are solid/dashed).
REFERENCE_COLORS = ("tab:red", "tab:purple", "tab:brown", "tab:pink", "tab:olive", "tab:cyan", "tab:gray", "black")


def parse_reference(text):
    """'label=value@color', 'label=value' or a bare number, comma separated.

    Returns (label, value, color) triples; color is None when the caller should pick one.
    """
    references = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        color = None
        if "@" in part:
            part, _, color = part.partition("@")
            color = color.strip() or None
        label, _, raw = part.partition("=")
        try:
            value = float(raw if "=" in part else part)
        except ValueError:
            raise ValueError(f"--reference {part!r} is not a number or label=number") from None
        references.append((((label.strip() or f"{value:g}") if "=" in part else f"ref {value:g}"), value, color))
    return references


def plot_runs(run_dirs, metrics=("train", "val"), references=(), init_loss=False, show_events=True, output="artifacts/plots/training_curves.png", show=False):
    """Draw one curve per run per metric, plus reference lines, and save the figure."""
    if not show:
        import matplotlib

        matplotlib.use("Agg")  # headless: saving must not need a display
    import matplotlib.pyplot as plt

    series = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        evals, events = read_log(run_dir)
        if not evals:
            print(f"note: {run_dir} has no eval lines in log.jsonl, skipped", file=sys.stderr)
            continue
        series.append({"name": run_dir.name, "evals": evals, "events": events, "config": read_config(run_dir)})
    if not series:
        raise ValueError("none of those runs has eval lines in log.jsonl to plot")

    fig, ax = plt.subplots(figsize=(10, 6), dpi=140)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    drew_resume = False

    for index, run in enumerate(series):
        color = colors[index % len(colors)]
        steps = [entry["step"] for entry in run["evals"]]
        for metric in metrics:
            values = [entry[metric] for entry in run["evals"]]
            ax.plot(
                steps,
                values,
                "-" if metric == "train" else "--",
                color=color,
                linewidth=1.7,
                alpha=0.95 if metric == "val" else 0.5,
                label=f"{run['name']} {metric}",
            )
        if show_events:
            for event in run["events"]:
                if event.get("event") == "resumed":
                    ax.axvline(event["step"], color=color, alpha=0.35, linewidth=1.0, linestyle=":")
                    drew_resume = True

    if drew_resume:
        ax.plot([], [], ":", color="gray", alpha=0.6, label="resume point")

    from matplotlib.colors import is_color_like

    color_index = 0

    def reference_color(chosen):
        nonlocal color_index
        if chosen is not None:
            if not is_color_like(chosen):
                raise ValueError(f"unknown colour {chosen!r} in --reference; use a matplotlib colour name or hex")
            return chosen
        color = REFERENCE_COLORS[color_index % len(REFERENCE_COLORS)]
        color_index += 1
        return color

    for label, value, chosen in references:
        ax.axhline(value, color=reference_color(chosen), linestyle=":", linewidth=1.4, alpha=0.85, label=label)

    if init_loss:
        vocabs = sorted({run["config"].get("model", {}).get("vocab_size") for run in series} - {None})
        for vocab in vocabs:
            value = math.log(vocab)
            ax.axhline(
                value,
                color=reference_color(None),
                linestyle="-.",
                linewidth=1.4,
                alpha=0.85,
                label=f"ln V = {value:.4f} (V={vocab})",
            )

    ax.set_xlabel("step")
    ax.set_ylabel("loss (nats)")
    ax.set_title("loss by step" if len(series) == 1 else f"loss by step, {len(series)} runs")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2 if len(series) > 2 else 1)
    fig.tight_layout()

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    print(f"saved {output} ({len(series)} run(s), metrics: {', '.join(metrics)})")
    if show:
        plt.show()
    plt.close(fig)
    return output
