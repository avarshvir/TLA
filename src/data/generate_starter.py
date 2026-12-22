import argparse
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import nltk
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.data.schema import OddOneOutSample, save_jsonl


def ensure_wordnet() -> None:
    for pkg in ("corpora/wordnet", "corpora/omw-1.4"):
        try:
            nltk.data.find(pkg)
        except LookupError:
            nltk.download(pkg.split("/")[-1], quiet=True)


def extract_wordnet_categories(min_members: int = 8, max_members: int = 40) -> Dict[str, List[str]]:
    """Collect clean, disjoint-ish noun sibling groups from WordNet hyponyms."""
    from nltk.corpus import wordnet as wn

    categories: Dict[str, List[str]] = {}
    used_words = set()

    for syn in wn.all_synsets(pos=wn.NOUN):
        hyponyms = syn.hyponyms()
        if len(hyponyms) < min_members:
            continue

        members: List[str] = []
        for h in hyponyms:
            name = h.lemmas()[0].name().replace("_", " ").lower()
            # Keep clean alphabetic concepts (1-2 words, reasonable length)
            if (
                name.replace(" ", "").isalpha()
                and len(name.split()) <= 2
                and 3 <= len(name) <= 18
                and name not in used_words
            ):
                members.append(name)

        members = sorted(set(members))
        if len(members) >= min_members:
            selected = members[:max_members]
            cat_name = syn.name().split(".")[0]
            if cat_name not in categories:
                categories[cat_name] = selected
                used_words.update(selected)

    return categories


def make_wordnet_samples(
    cat_pool: Dict[str, List[str]],
    n_samples: int,
    rng: random.Random,
    prefix: str,
) -> List[OddOneOutSample]:
    cat_names = list(cat_pool.keys())
    samples: List[OddOneOutSample] = []

    for idx in range(n_samples):
        group_size = rng.choice([4, 5])
        maj_cat, odd_cat = rng.sample(cat_names, 2)
        maj_words = rng.sample(cat_pool[maj_cat], group_size - 1)

        # Match outlier length loosely to majority mean length to prevent length shortcuts
        avg_len = sum(len(w) for w in maj_words) / len(maj_words)
        odd_candidates = sorted(cat_pool[odd_cat], key=lambda w: abs(len(w) - avg_len))
        odd_word = rng.choice(odd_candidates[: max(3, len(odd_candidates) // 3)])

        items = maj_words + [odd_word]
        rng.shuffle(items)
        odd_index = items.index(odd_word)

        samples.append(
            OddOneOutSample(
                id=f"{prefix}_wn_{idx:05d}",
                items=items,
                odd_index=odd_index,
                reason_category="taxonomic_wordnet",
                split_group=f"wn:{maj_cat}",
                difficulty="medium",
                context=None,
                reason=f"Others are types of {maj_cat}; '{odd_word}' is a type of {odd_cat}.",
            )
        )
    return samples


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for d in range(2, int(n ** 0.5) + 1):
        if n % d == 0:
            return False
    return True


def make_numeric_samples(
    rules: List[str],
    n_samples: int,
    rng: random.Random,
    prefix: str,
) -> List[OddOneOutSample]:
    """Generate 2-digit numerical reasoning puzzles (equal digit length avoids length leaks)."""
    pool_2digit = list(range(10, 100))
    primes = [x for x in pool_2digit if is_prime(x)]
    composites = [x for x in pool_2digit if not is_prime(x)]
    evens = [x for x in pool_2digit if x % 2 == 0]
    odds = [x for x in pool_2digit if x % 2 == 1]
    mult3 = [x for x in pool_2digit if x % 3 == 0]
    non_mult3 = [x for x in pool_2digit if x % 3 != 0]
    mult5 = [x for x in pool_2digit if x % 5 == 0]
    non_mult5 = [x for x in pool_2digit if x % 5 != 0]
    squares = [x * x for x in range(4, 10)]  # 16, 25, 36, 49, 64, 81
    non_squares = [x for x in pool_2digit if x not in squares]

    rule_pools = {
        "even_vs_odd": (evens, odds, "even numbers"),
        "odd_vs_even": (odds, evens, "odd numbers"),
        "prime_vs_composite": (primes, composites, "prime numbers"),
        "mult3_vs_non": (mult3, non_mult3, "multiples of 3"),
        "mult5_vs_non": (mult5, non_mult5, "multiples of 5"),
        "square_vs_non": (squares, non_squares, "perfect squares"),
    }

    samples: List[OddOneOutSample] = []
    for idx in range(n_samples):
        rule = rng.choice(rules)
        maj_pool, odd_pool, desc = rule_pools[rule]
        group_size = rng.choice([4, 5])
        maj_nums = rng.sample(maj_pool, group_size - 1)
        odd_num = rng.choice(odd_pool)

        items = [str(x) for x in maj_nums + [odd_num]]
        rng.shuffle(items)
        odd_index = items.index(str(odd_num))

        samples.append(
            OddOneOutSample(
                id=f"{prefix}_num_{idx:05d}",
                items=items,
                odd_index=odd_index,
                reason_category=f"numeric_{rule}",
                split_group=f"num:{rule}",
                difficulty="easy" if "even" in rule else "hard",
                context="number property",
                reason=f"Others are {desc}; {odd_num} is not.",
            )
        )
    return samples


def _item_surface_features(item: str) -> np.ndarray:
    n = max(len(item), 1)
    return np.array(
        [
            float(len(item)),
            float(len(item.split())),
            sum(c.isdigit() for c in item) / n,
            sum(c.isupper() for c in item) / n,
            sum(c.lower() in "aeiou" for c in item) / n,
        ],
        dtype=np.float32,
    )


def run_surface_bias_check(
    train_samples: List[OddOneOutSample],
    eval_samples: List[OddOneOutSample],
) -> Tuple[float, float]:
    """Train a group-relative surface classifier to detect formatting/length shortcuts."""
    def featurize(samples: List[OddOneOutSample]):
        X_rows, y_rows = [], []
        for s in samples:
            feats = np.stack([_item_surface_features(it) for it in s.items], axis=0)
            rel = feats - feats.mean(axis=0, keepdims=True)
            for i in range(len(s.items)):
                X_rows.append(rel[i])
                y_rows.append(1 if i == s.odd_index else 0)
        return np.array(X_rows), np.array(y_rows)

    X_train, y_train = featurize(train_samples)
    clf = LogisticRegression(max_iter=500)
    clf.fit(X_train, y_train)

    correct = 0
    chance_sum = 0.0
    for s in eval_samples:
        feats = np.stack([_item_surface_features(it) for it in s.items], axis=0)
        rel = feats - feats.mean(axis=0, keepdims=True)
        probs = clf.predict_proba(rel)[:, 1]
        if int(np.argmax(probs)) == s.odd_index:
            correct += 1
        chance_sum += 1.0 / len(s.items)

    return correct / len(eval_samples), chance_sum / len(eval_samples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TLA Phase 0 starter dataset.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/splits/starter_v1",
        help="Output directory for JSONL splits.",
    )
    parser.add_argument("--num-train", type=int, default=10000)
    parser.add_argument("--num-val", type=int, default=1000)
    parser.add_argument("--num-test-familiar", type=int, default=1000)
    parser.add_argument("--num-test-unseen", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    ensure_wordnet()

    all_cats = extract_wordnet_categories()
    cat_keys = sorted(all_cats.keys())
    rng.shuffle(cat_keys)

    # Hold out 20% of WordNet categories strictly for unseen-concept testing
    unseen_cut = max(10, int(len(cat_keys) * 0.20))
    unseen_cats = {k: all_cats[k] for k in cat_keys[:unseen_cut]}
    seen_cats = {k: all_cats[k] for k in cat_keys[unseen_cut:]}

    # Hold out 2 numeric rules strictly for unseen-relationship testing
    seen_num_rules = ["even_vs_odd", "odd_vs_even", "mult3_vs_non", "mult5_vs_non"]
    unseen_num_rules = ["prime_vs_composite", "square_vs_non"]

    print(f"WordNet categories: {len(seen_cats)} seen | {len(unseen_cats)} unseen")

    def build_split(wn_pool, num_rules, total, prefix):
        n_num = int(total * 0.20)
        n_wn = total - n_num
        split = make_wordnet_samples(wn_pool, n_wn, rng, prefix) + make_numeric_samples(
            num_rules, n_num, rng, prefix
        )
        rng.shuffle(split)
        return split

    train_data = build_split(seen_cats, seen_num_rules, args.num_train, "train")
    val_data = build_split(seen_cats, seen_num_rules, args.num_val, "val")
    test_fam = build_split(seen_cats, seen_num_rules, args.num_test_familiar, "test_fam")
    test_unseen = build_split(unseen_cats, unseen_num_rules, args.num_test_unseen, "test_unseen")

    # Verify zero WordNet category leakage between train and unseen test
    train_groups = {s.split_group for s in train_data}
    unseen_groups = {s.split_group for s in test_unseen}
    overlap = train_groups & unseen_groups
    assert not overlap, f"Split leakage detected: {overlap}"

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    save_jsonl(train_data, str(out_path / "train.jsonl"))
    save_jsonl(val_data, str(out_path / "val.jsonl"))
    save_jsonl(test_fam, str(out_path / "test_familiar.jsonl"))
    save_jsonl(test_unseen, str(out_path / "test_unseen.jsonl"))

    bias_acc, chance_acc = run_surface_bias_check(train_data, test_unseen)
    print(f"Saved splits to: {out_path}")
    print(
        f"Counts -> train: {len(train_data)}, val: {len(val_data)}, "
        f"test_familiar: {len(test_fam)}, test_unseen: {len(test_unseen)}"
    )
    print(f"Surface-bias check (Unseen Test): {bias_acc:.2%} vs random chance {chance_acc:.2%}")
    if bias_acc > chance_acc + 0.08:
        print("WARNING: Surface bias is elevated (>8% over chance). Inspect generator before training.")
    else:
        print("PASS: Surface-bias sanity check is clean.")


if __name__ == "__main__":
    main()