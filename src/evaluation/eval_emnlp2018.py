import argparse
import random
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List

import torch

from src.data.schema import OddOneOutSample
from src.evaluation.benchmark_suite import load_model_from_checkpoint, predict_samples

EMNLP_TAR_URL = "https://raw.githubusercontent.com/gabrielStanovsky/odd-man-out/master/data.tar.gz"

TARGET_FILES = [
    ("common1.tsv", "Common_Dev"),
    ("common2.tsv", "Common_Test"),
    ("proper1.tsv", "Proper_Dev"),
    ("proper2.tsv", "Proper_Test"),
    ("crowdsourced_filtered.tsv", "Crowd_Test"),
]


def download_and_extract(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    tar_path = data_dir / "data.tar.gz"

    if not any(data_dir.rglob("common1.tsv")):
        if not tar_path.exists():
            print(f"Downloading EMNLP 2018 Odd-Man-Out dataset to {tar_path}...")
            urllib.request.urlretrieve(EMNLP_TAR_URL, tar_path)
        print("Extracting data.tar.gz...")
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(path=data_dir)
    return data_dir


def load_tsv_puzzles(
    tsv_path: Path,
    split_name: str,
    use_category_hint: bool = False,
    seed: int = 42,
) -> List[OddOneOutSample]:
    """Parse TSV lines: CATEGORY <tab> ODD-MAN <tab> ANSWER1 <tab> ANSWER2 ..."""
    rng = random.Random(seed)
    samples: List[OddOneOutSample] = []

    with open(tsv_path, "r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            parts = [p.strip() for p in line.strip().split("\t") if p.strip()]
            if len(parts) < 4:
                continue

            category = parts[0]
            odd_item = parts[1]
            in_group = parts[2:]

            items = [odd_item] + in_group
            order = list(range(len(items)))
            rng.shuffle(order)
            shuffled_items = [items[i] for i in order]
            odd_idx = order.index(0)

            samples.append(
                OddOneOutSample(
                    id=f"emnlp_{split_name}_{idx:04d}",
                    items=shuffled_items,
                    odd_index=odd_idx,
                    reason_category=category,
                    split_group=f"emnlp:{split_name}",
                    difficulty="human",
                    context=category if use_category_hint else None,
                )
            )
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot eval on EMNLP 2018 Odd-Man-Out.")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="Paths to best.pt files.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/external/emnlp2018_odd_man_out",
        help="Where to download/cache the EMNLP 2018 TSV files.",
    )
    parser.add_argument(
        "--use-category-hint",
        action="store_true",
        help="Pass the hidden category as context (off by default for a fair blind test).",
    )
    parser.add_argument("--show-samples", type=int, default=0, help="Show N sample predictions for the last model.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = download_and_extract(Path(args.data_dir))

    datasets: Dict[str, List[OddOneOutSample]] = {}
    for fname, label in TARGET_FILES:
        matches = list(root.rglob(fname))
        if matches:
            datasets[label] = load_tsv_puzzles(matches[0], label, use_category_hint=args.use_category_hint)
        else:
            print(f"Warning: {fname} not found inside {root}")

    total_puzzles = sum(len(v) for v in datasets.values())
    mode_str = "WITH CATEGORY HINT" if args.use_category_hint else "BLIND ZERO-SHOT (no hints)"
    print(f"\nEMNLP 2018 Odd-Man-Out Benchmark | {mode_str} | {total_puzzles} human puzzles on {device}")
    for label, ds in datasets.items():
        print(f"  - {label:<12}: {len(ds)} puzzles")
    print()

    header = f"{'Checkpoint':<24} | {'Model':<8} | " + " | ".join(f"{k:<11}" for k in datasets.keys()) + " | Overall"
    print(header)
    print("-" * len(header))

    last_preds = None
    last_ds = None

    for ckpt_path in args.checkpoints:
        name = Path(ckpt_path).parent.name
        model, collator, cfg = load_model_from_checkpoint(ckpt_path, device)

        scores = []
        total_correct = 0
        total_count = 0

        for label, ds in datasets.items():
            preds, probs, _ = predict_samples(model, collator, ds, device)
            correct = sum(int(p == s.odd_index) for p, s in zip(preds, ds))
            acc = correct / max(len(ds), 1)
            scores.append(f"{acc:10.1%}")
            total_correct += correct
            total_count += len(ds)
            if label == "Common_Test":
                last_preds = (preds, probs)
                last_ds = ds

        overall = total_correct / max(total_count, 1)
        print(f"{name:<24} | {cfg.get('model', 'baseline'):<8} | " + " | ".join(scores) + f" | {overall:6.1%}")

    if args.show_samples > 0 and last_preds is not None and last_ds is not None:
        preds, probs = last_preds
        print(f"\nSample predictions on Common_Test (last checkpoint):")
        for s, p, pr in list(zip(last_ds, preds, probs))[: args.show_samples]:
            status = "OK  " if p == s.odd_index else "MISS"
            print(
                f"  [{status}] {s.items} | pred='{s.items[p]}' ({pr[p]:.0%}) "
                f"| true='{s.items[s.odd_index]}' (cat: {s.reason_category})"
            )


if __name__ == "__main__":
    main()