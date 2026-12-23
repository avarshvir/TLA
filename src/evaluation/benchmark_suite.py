import argparse
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import OddOneOutCollator, OddOneOutDataset
from src.data.schema import OddOneOutSample, load_jsonl
from src.models.arem import AREMModel
from src.models.baseline import TransformerBaseline
from src.models.hybrid_tla import HybridTLAModel


CURATED_REALWORLD: List[OddOneOutSample] = [
    OddOneOutSample(
        id="rw_01", items=["apple", "mango", "banana", "carrot"], odd_index=3,
        reason_category="taxonomic", split_group="rw", difficulty="easy",
        reason="Carrot is a vegetable; others are fruits."
    ),
    OddOneOutSample(
        id="rw_02", items=["Python", "Java", "C++", "HTML"], odd_index=3,
        reason_category="programming", split_group="rw", difficulty="easy",
        context="programming languages", reason="HTML is a markup language."
    ),
    OddOneOutSample(
        id="rw_03", items=["HTML", "CSS", "JavaScript", "C++"], odd_index=3,
        reason_category="programming", split_group="rw", difficulty="medium",
        context="frontend web technologies", reason="C++ is not a core browser frontend technology."
    ),
    OddOneOutSample(
        id="rw_04", items=["Mercury", "Venus", "Mars", "Moon", "Jupiter"], odd_index=3,
        reason_category="science", split_group="rw", difficulty="easy",
        reason="Moon is a natural satellite; others are planets."
    ),
    OddOneOutSample(
        id="rw_05", items=["whale", "dolphin", "bat", "shark", "elephant"], odd_index=3,
        reason_category="biology", split_group="rw", difficulty="hard",
        reason="Shark is a fish; others are mammals."
    ),
    OddOneOutSample(
        id="rw_06", items=["Paris", "Tokyo", "London", "Brazil", "Berlin"], odd_index=3,
        reason_category="geography", split_group="rw", difficulty="easy",
        reason="Brazil is a country; others are capital cities."
    ),
    OddOneOutSample(
        id="rw_07", items=["oxygen", "hydrogen", "nitrogen", "water", "helium"], odd_index=3,
        reason_category="chemistry", split_group="rw", difficulty="medium",
        reason="Water is a compound; others are chemical elements."
    ),
    OddOneOutSample(
        id="rw_08", items=["violin", "cello", "guitar", "harp", "trumpet", "banjo"], odd_index=4,
        reason_category="music", split_group="rw", difficulty="easy",
        reason="Trumpet is a brass instrument; others are string instruments."
    ),
    OddOneOutSample(
        id="rw_09", items=["SQLite", "PostgreSQL", "MySQL", "Redis", "Docker"], odd_index=4,
        reason_category="tech", split_group="rw", difficulty="medium",
        reason="Docker is a container platform; others are databases."
    ),
    OddOneOutSample(
        id="rw_10", items=["12", "18", "24", "31", "36"], odd_index=3,
        reason_category="numeric", split_group="rw", difficulty="easy",
        context="number property", reason="31 is odd/prime; others are even multiples of 6."
    ),
    OddOneOutSample(
        id="rw_11", items=["16", "25", "36", "49", "52"], odd_index=4,
        reason_category="numeric", split_group="rw", difficulty="hard",
        context="number property", reason="52 is not a perfect square."
    ),
    OddOneOutSample(
        id="rw_12", items=["run", "jump", "swim", "climb", "table"], odd_index=4,
        reason_category="grammar", split_group="rw", difficulty="easy",
        reason="Table is a noun; others are action verbs."
    ),
    OddOneOutSample(
        id="rw_13", items=["hammer", "wrench", "screwdriver", "pliers", "nail"], odd_index=4,
        reason_category="functional", split_group="rw", difficulty="medium",
        reason="Nail is a fastener; others are hand tools."
    ),
    OddOneOutSample(
        id="rw_14", items=["PyTorch", "TensorFlow", "JAX", "Keras", "Photoshop"], odd_index=4,
        reason_category="ai_tools", split_group="rw", difficulty="easy",
        reason="Photoshop is an image editor; others are deep learning frameworks."
    ),
    OddOneOutSample(
        id="rw_15", items=["ice", "steam", "rain", "snow", "granite"], odd_index=4,
        reason_category="science", split_group="rw", difficulty="medium",
        reason="Granite is rock; others are forms of water."
    ),
]


def load_model_from_checkpoint(ckpt_path: str, device: str) -> Tuple[torch.nn.Module, OddOneOutCollator, Dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model_type = cfg.get("model", "baseline")
    backbone = cfg.get("backbone", "sentence-transformers/all-MiniLM-L6-v2")
    max_len = cfg.get("max_item_length", 24)

    if model_type == "arem":
        model = AREMModel(backbone_name=backbone)
    elif model_type == "tla_cfc":
        model = HybridTLAModel(backbone_name=backbone, cell_type="cfc")
    elif model_type == "tla_gru":
        model = HybridTLAModel(backbone_name=backbone, cell_type="gru")
    else:
        model = TransformerBaseline(backbone_name=backbone)

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    collator = OddOneOutCollator(backbone, max_item_length=max_len)
    return model, collator, cfg


@torch.no_grad()
def predict_samples(
    model: torch.nn.Module,
    collator: OddOneOutCollator,
    samples: List[OddOneOutSample],
    device: str,
    batch_size: int = 32,
) -> Tuple[List[int], List[np.ndarray], float]:
    loader = DataLoader(samples, batch_size=batch_size, shuffle=False, collate_fn=collator)
    preds: List[int] = []
    prob_list: List[np.ndarray] = []

    amp_enabled = device.startswith("cuda")
    if amp_enabled:
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        item_mask = batch["item_mask"].to(device)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            logits = model(input_ids, attention_mask, item_mask)

        logits_fp32 = logits.float().masked_fill(~item_mask, -1e9)
        probs = F.softmax(logits_fp32, dim=-1).cpu().numpy()
        batch_preds = logits_fp32.argmax(dim=-1).cpu().tolist()
        mask_lens = item_mask.sum(dim=-1).cpu().tolist()

        for p, pr, n_valid in zip(batch_preds, probs, mask_lens):
            preds.append(int(p))
            prob_list.append(pr[: int(n_valid)])

    if amp_enabled:
        torch.cuda.synchronize()
    ms_per_sample = ((time.perf_counter() - t0) * 1000.0) / max(len(samples), 1)
    return preds, prob_list, ms_per_sample


def run_permutation_robustness(
    model: torch.nn.Module,
    collator: OddOneOutCollator,
    samples: List[OddOneOutSample],
    device: str,
    num_trials: int = 3,
    seed: int = 42,
) -> Tuple[float, float]:
    """Check whether shuffling item order ever changes which item is predicted as the outlier."""
    rng = random.Random(seed)
    base_preds, _, ms_per_sample = predict_samples(model, collator, samples, device)
    base_items = [s.items[p] for s, p in zip(samples, base_preds)]

    flips = 0
    total = 0
    for _ in range(num_trials):
        shuffled: List[OddOneOutSample] = []
        for s in samples:
            perm = list(range(len(s.items)))
            rng.shuffle(perm)
            shuffled.append(
                OddOneOutSample(
                    id=s.id,
                    items=[s.items[i] for i in perm],
                    odd_index=perm.index(s.odd_index),
                    reason_category=s.reason_category,
                    split_group=s.split_group,
                    difficulty=s.difficulty,
                    context=s.context,
                )
            )
        shuf_preds, _, _ = predict_samples(model, collator, shuffled, device)
        for s_shuf, p_idx, orig_item in zip(shuffled, shuf_preds, base_items):
            if s_shuf.items[p_idx] != orig_item:
                flips += 1
            total += 1

    return (flips / max(total, 1)), ms_per_sample


def run_interactive(model: torch.nn.Module, collator: OddOneOutCollator, device: str) -> None:
    print("\n=== TLA INTERACTIVE MODE (type 'quit' to exit) ===")
    while True:
        raw = input("\nItems (comma-separated): ").strip()
        if raw.lower() in {"quit", "exit", "q"}:
            break
        items = [x.strip() for x in raw.split(",") if x.strip()]
        if len(items) < 3:
            print("Enter at least 3 comma-separated items.")
            continue
        ctx = input("Optional context (press Enter to skip): ").strip() or None

        sample = OddOneOutSample(
            id="interactive",
            items=items,
            odd_index=0,
            reason_category="interactive",
            split_group="interactive",
            context=ctx,
        )
        preds, probs, ms = predict_samples(model, collator, [sample], device, batch_size=1)
        p_idx = preds[0]
        p_vec = probs[0]

        print(f"Predicted outlier: '{items[p_idx]}' (confidence: {p_vec[p_idx]:.1%}, {ms:.2f} ms)")
        for item, score in sorted(zip(items, p_vec), key=lambda kv: kv[1], reverse=True):
            bar = "#" * int(score * 25)
            print(f"  {item:<18} {score:6.1%}  {bar}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark saved TLA checkpoints.")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="Paths to best.pt files.")
    parser.add_argument("--unseen-jsonl", type=str, default=None, help="Path to test_unseen.jsonl for Suite 5.")
    parser.add_argument("--custom-jsonl", type=str, default=None, help="Optional external JSONL benchmark.")
    parser.add_argument("--show-errors", action="store_true", help="Print wrong predictions on curated suite.")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive CLI on the first checkpoint.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    unseen_samples = load_jsonl(args.unseen_jsonl) if args.unseen_jsonl else None
    custom_samples = load_jsonl(args.custom_jsonl) if args.custom_jsonl else None

    print(f"Running Phase 2 Benchmark Suite on {device}\n")

    first_loaded = None
    for ckpt_path in args.checkpoints:
        name = Path(ckpt_path).parent.name
        model, collator, cfg = load_model_from_checkpoint(ckpt_path, device)
        if first_loaded is None:
            first_loaded = (model, collator)

        rw_preds, rw_probs, rw_ms = predict_samples(model, collator, CURATED_REALWORLD, device)
        rw_acc = sum(int(p == s.odd_index) for p, s in zip(rw_preds, CURATED_REALWORLD)) / len(CURATED_REALWORLD)

        line = f"[{name:<22}] model={cfg.get('model', 'baseline'):<8} | Curated_15={rw_acc:6.1%}"

        if unseen_samples:
            flip_rate, ms_unseen = run_permutation_robustness(model, collator, unseen_samples, device)
            line += f" | FlipRate={flip_rate:.2%} | Latency={ms_unseen:.2f} ms/ex"

        if custom_samples:
            c_preds, _, _ = predict_samples(model, collator, custom_samples, device)
            c_acc = sum(int(p == s.odd_index) for p, s in zip(c_preds, custom_samples)) / len(custom_samples)
            line += f" | Custom={c_acc:6.1%}"

        print(line)

        if args.show_errors:
            for s, p, pr in zip(CURATED_REALWORLD, rw_preds, rw_probs):
                if p != s.odd_index:
                    print(
                        f"   MISS {s.id}: items={s.items} | pred='{s.items[p]}' ({pr[p]:.1%}) "
                        f"vs true='{s.items[s.odd_index]}' ({pr[s.odd_index]:.1%})"
                    )

    if args.interactive and first_loaded is not None:
        run_interactive(first_loaded[0], first_loaded[1], device)


if __name__ == "__main__":
    main()