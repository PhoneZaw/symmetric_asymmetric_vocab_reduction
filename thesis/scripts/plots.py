"""Draw the result figures from quality.jsonl and efficiency.jsonl."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from collections import defaultdict

import matplotlib.pyplot as plt

from VocabReduction.records import latest_rows, score_path


def matching(rows, lang, device="cuda", dtype="fp32"):
    return [
        row for row in rows
        if row.get("lang") == lang and row.get("device") == device and row.get("dtype") == dtype
    ]


def save_figure(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"Saved {path}")


def plot_threshold(quality, efficiency, output_dir):
    orders = {
        "prune-then-ft": [
            "mbart-my-P4-ft", "mbart-my-P5-ft", "symmetric-mbart-en-my-ft",
            "mbart-my-P7-ft", "mbart-my-P0-ft", "mbart-large-50-m2m-ft",
        ],
        "ft-then-prune": [
            "mbart-ft-my-P4", "mbart-ft-my-P5", "symmetric-mbart-ft-en-my",
            "mbart-ft-my-P7", "mbart-ft-my-P0", "mbart-large-50-m2m-ft",
        ],
    }
    quality_by_name = {row["model"]: row for row in matching(quality, "my")}
    efficiency_by_name = {row["model"]: row for row in matching(efficiency, "my")}
    figure, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    drawn = False
    for order, names in orders.items():
        points = []
        for name in names:
            quality_row = quality_by_name.get(name)
            efficiency_row = efficiency_by_name.get(name)
            if quality_row is None or efficiency_row is None:
                continue
            points.append((efficiency_row["source_vocab"], quality_row, efficiency_row))
        if not points:
            continue
        drawn = True
        points.sort(key=lambda point: point[0])
        vocabs = [point[0] for point in points]
        axes[0].plot(vocabs, [point[1]["BLEU"] for point in points], marker="o", label=order)
        axes[1].plot(vocabs, [point[1]["chrF"] for point in points], marker="o", label=order)
        axes[2].plot(vocabs, [point[2]["latency_ms"] for point in points], marker="o", label=order)
    if not drawn:
        print("Skipping vocabulary-size figure; threshold scores are missing.")
        plt.close(figure)
        return
    axes[0].set_ylabel("BLEU")
    axes[1].set_ylabel("chrF")
    axes[2].set_ylabel("Latency (ms/sentence)")
    axes[2].set_xlabel("Vocabulary size")
    axes[0].legend()
    save_figure(figure, output_dir / "vocabulary_size.png")


def plot_orders(quality, output_dir):
    pairs = [
        ("en-my", "symmetric-mbart-en-my-ft", "symmetric-mbart-ft-en-my", "my"),
        ("en-th", "symmetric-mbart-en-th-ft", "symmetric-mbart-ft-en-th", "th"),
        ("en-de", "symmetric-mbart-en-de-ft", "symmetric-mbart-ft-en-de", "de"),
    ]
    for metric, filename in (("BLEU", "bleu_by_order.png"), ("chrF", "chrf_by_order.png")):
        figure, axis = plt.subplots(figsize=(7, 4))
        left, right = [], []
        complete = True
        for _label, left_name, right_name, lang in pairs:
            rows = {row["model"]: row for row in matching(quality, lang)}
            if left_name not in rows or right_name not in rows:
                complete = False
                break
            left.append(rows[left_name][metric])
            right.append(rows[right_name][metric])
        if not complete:
            print(f"Skipping {filename}; some {metric} scores are missing.")
            plt.close(figure)
            continue
        positions = range(len(pairs))
        width = 0.35
        axis.bar([position - width / 2 for position in positions], left, width, label="prune-then-ft")
        axis.bar([position + width / 2 for position in positions], right, width, label="ft-then-prune")
        axis.set_xticks(list(positions))
        axis.set_xticklabels([pair[0] for pair in pairs])
        axis.set_ylabel(metric)
        axis.legend()
        save_figure(figure, output_dir / filename)


def plot_hardware(efficiency, output_dir):
    names = ["mbart-large-50-m2m-ft", "symmetric-mbart-en-my-ft", "asymmetric-mbart-en-my-ft"]
    grouped = defaultdict(dict)
    for row in efficiency:
        if row.get("lang") == "my" and row["model"] in names and "latency_ms" in row:
            grouped[(row.get("device"), row.get("dtype"))][row["model"]] = row["latency_ms"]
    wanted = [("cuda", "fp32"), ("cpu", "fp32")]
    if any(key not in grouped or len(grouped[key]) < len(names) for key in wanted):
        print("Skipping hardware figure; GPU FP32 or CPU latency is missing.")
        return
    figure, axes = plt.subplots(2, 1, figsize=(7, 6))
    for axis, key in zip(axes, wanted):
        axis.bar(names, [grouped[key][name] for name in names])
        axis.set_ylabel("Latency (ms/sentence)")
        axis.set_title(f"{key[0]} {key[1]}")
        axis.tick_params(axis="x", labelrotation=15)
    save_figure(figure, output_dir / "hardware_latency.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=score_path("figures"))
    args = parser.parse_args()
    quality = latest_rows(score_path("quality.jsonl"))
    efficiency = latest_rows(score_path("efficiency.jsonl"))
    plot_threshold(quality, efficiency, args.output_dir)
    plot_orders(quality, args.output_dir)
    plot_hardware(efficiency, args.output_dir)


if __name__ == "__main__":
    main()
