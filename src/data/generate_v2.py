import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple

import nltk
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.data.schema import OddOneOutSample, save_jsonl


# Seen real-world domain categories (used in train / val / test_familiar)
SEEN_DOMAINS: Dict[str, Tuple[str, List[str]]] = {
    "fruits": ("fruits", ["apple", "mango", "banana", "orange", "grape", "pear", "peach", "plum", "cherry", "kiwi", "papaya", "melon"]),
    "vegetables": ("vegetables", ["carrot", "broccoli", "spinach", "potato", "onion", "cabbage", "radish", "celery", "turnip", "cauliflower"]),
    "prog_languages": ("programming languages", ["Python", "Java", "C++", "Rust", "Go", "Kotlin", "Swift", "Ruby", "TypeScript", "C#"]),
    "markup_style": ("markup or styling formats", ["HTML", "CSS", "XML", "Markdown", "YAML", "JSON", "TOML", "SVG"]),
    "databases": ("databases", ["SQLite", "PostgreSQL", "MySQL", "Redis", "MongoDB", "Cassandra", "Oracle", "MariaDB", "DynamoDB"]),
    "devops_tools": ("DevOps tools", ["Docker", "Kubernetes", "Terraform", "Ansible", "Jenkins", "GitHub Actions", "Helm", "Vagrant"]),
    "planets": ("planets", ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]),
    "elements": ("chemical elements", ["oxygen", "hydrogen", "nitrogen", "helium", "carbon", "iron", "gold", "silver", "copper", "neon"]),
    "compounds": ("chemical compounds", ["water", "salt", "ammonia", "methane", "glucose", "ethanol", "acetone", "vinegar", "quartz"]),
    "capitals": ("capital cities", ["Paris", "Tokyo", "London", "Berlin", "Ottawa", "Canberra", "Madrid", "Rome", "Seoul", "Delhi"]),
    "countries": ("countries", ["Brazil", "Canada", "Japan", "France", "Germany", "India", "Egypt", "Mexico", "Norway", "Kenya"]),
    "mammals": ("mammals", ["whale", "dolphin", "bat", "elephant", "tiger", "wolf", "otter", "kangaroo", "horse", "bear"]),
    "fish": ("fish", ["shark", "salmon", "tuna", "trout", "cod", "herring", "sardine", "mackerel", "catfish", "halibut"]),
    "birds": ("birds", ["eagle", "sparrow", "owl", "penguin", "falcon", "parrot", "pigeon", "robin", "hawk", "swan"]),
    "action_verbs": ("action verbs", ["run", "jump", "swim", "climb", "throw", "sprint", "crawl", "kick", "leap", "dive"]),
    "furniture": ("furniture", ["table", "chair", "sofa", "desk", "bed", "wardrobe", "bookshelf", "stool", "cabinet", "bench"]),
    "hand_tools": ("hand tools", ["hammer", "wrench", "screwdriver", "pliers", "chisel", "handsaw", "mallet", "trowel", "crowbar"]),
    "fasteners": ("fasteners", ["nail", "screw", "bolt", "rivet", "staple", "washer", "pin", "clip", "anchor"]),
    "string_instruments": ("string instruments", ["violin", "cello", "guitar", "harp", "banjo", "viola", "ukulele", "mandolin", "sitar"]),
    "brass_instruments": ("brass instruments", ["trumpet", "trombone", "tuba", "french horn", "cornet", "bugle", "euphonium"]),
}

# Strictly held-out real-world categories (NEVER seen during training -> test_unseen only)
UNSEEN_DOMAINS: Dict[str, Tuple[str, List[str]]] = {
    "dl_frameworks": ("deep learning frameworks", ["PyTorch", "TensorFlow", "JAX", "Keras", "MXNet", "Flax", "Chainer", "PaddlePaddle"]),
    "design_apps": ("design or media apps", ["Photoshop", "Illustrator", "Figma", "Blender", "Premiere", "Canva", "InDesign", "Lightroom"]),
    "water_forms": ("forms of water", ["ice", "steam", "rain", "snow", "hail", "frost", "fog", "dew", "sleet"]),
    "rocks": ("rocks and minerals", ["granite", "basalt", "marble", "slate", "limestone", "sandstone", "obsidian", "shale"]),
    "card_games": ("card games", ["poker", "bridge", "canasta", "uno", "blackjack", "rummy", "solitaire", "cribbage"]),
    "board_games": ("board games", ["chess", "checkers", "monopoly", "scrabble", "risk", "catan", "clue", "backgammon"]),
    "emotions": ("human emotions", ["joy", "anger", "fear", "sadness", "surprise", "disgust", "envy", "pride", "relief"]),
    "weather_events": ("weather events", ["tornado", "hurricane", "blizzard", "drought", "monsoon", "cyclone", "thunderstorm", "heatwave"]),
}

# Context-switching pairs: same/overlapping concepts, different odd-one-out depending on context
CONTEXT_PAIRS: List[Tuple[str, List[str], List[str]]] = [
    ("programming languages", ["Python", "Java", "C++", "Rust", "Go", "Ruby"], ["HTML", "CSS", "XML", "JSON"]),
    ("frontend web technologies", ["HTML", "CSS", "JavaScript", "TypeScript", "React", "Vue"], ["C++", "Rust", "SQL", "Assembly"]),
    ("aquatic animals", ["whale", "dolphin", "shark", "salmon", "tuna", "octopus"], ["bat", "elephant", "eagle", "lion"]),
    ("mammals", ["whale", "dolphin", "bat", "elephant", "lion", "wolf"], ["shark", "salmon", "eagle", "frog"]),
    ("drinks", ["gin", "vodka", "tequila", "wine", "whiskey", "rum"], ["poker", "bridge", "uno", "chess"]),
    ("card games", ["gin", "poker", "bridge", "canasta", "uno", "rummy"], ["vodka", "tequila", "wine", "coffee"]),
    ("metals", ["mercury", "iron", "gold", "silver", "copper", "lead"], ["helium", "oxygen", "mars", "venus"]),
    ("planets", ["Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Neptune"], ["Moon", "Sun", "gold", "iron"]),
]


def ensure_wordnet() -> None:
    for pkg in ("corpora/wordnet", "corpora/omw-1.4"):
        try:
            nltk.data.find(pkg)
        except LookupError:
            nltk.download(pkg.split("/")[-1], quiet=True)


def extract_wordnet_categories(min_members: int = 8, max_members: int = 40) -> Dict[str, List[str]]:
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
            if (
                name.replace(" ", "").isalpha()
                and len(name.split()) <= 2
                and 3 <= len(name) <= 18
                and name not in used_words
            ):
                members.append(name)
        members = sorted(set(members))
        if len(members) >= min_members:
            cat_name = syn.name().split(".")[0]
            if cat_name not in categories:
                categories[cat_name] = members[:max_members]
                used_words.update(members[:max_members])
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
        group_size = rng.choice([4, 5, 6])
        maj_cat, odd_cat = rng.sample(cat_names, 2)
        if len(cat_pool[maj_cat]) < group_size - 1:
            group_size = 4
        maj_words = rng.sample(cat_pool[maj_cat], group_size - 1)

        avg_len = sum(len(w) for w in maj_words) / len(maj_words)
        odd_candidates = sorted(cat_pool[odd_cat], key=lambda w: abs(len(w) - avg_len))
        odd_word = rng.choice(odd_candidates[: max(3, len(odd_candidates) // 3)])

        items = maj_words + [odd_word]
        rng.shuffle(items)
        # Include category context 30% of the time so the model works both with and without hints
        ctx = maj_cat.replace("_", " ") if rng.random() < 0.30 else None

        samples.append(
            OddOneOutSample(
                id=f"{prefix}_wn_{idx:05d}",
                items=items,
                odd_index=items.index(odd_word),
                reason_category="taxonomic_wordnet",
                split_group=f"wn:{maj_cat}",
                difficulty="medium",
                context=ctx,
                reason=f"Others belong to {maj_cat}; '{odd_word}' belongs to {odd_cat}.",
            )
        )
    return samples


def make_domain_samples(
    domain_pool: Dict[str, Tuple[str, List[str]]],
    n_samples: int,
    rng: random.Random,
    prefix: str,
) -> List[OddOneOutSample]:
    keys = list(domain_pool.keys())
    samples: List[OddOneOutSample] = []

    for idx in range(n_samples):
        maj_key, odd_key = rng.sample(keys, 2)
        maj_desc, maj_list = domain_pool[maj_key]
        odd_desc, odd_list = domain_pool[odd_key]

        group_size = rng.choice([4, 5, 6])
        group_size = min(group_size, len(maj_list) + 1)
        maj_items = rng.sample(maj_list, group_size - 1)
        odd_item = rng.choice(odd_list)

        items = maj_items + [odd_item]
        rng.shuffle(items)
        ctx = maj_desc if rng.random() < 0.50 else None

        samples.append(
            OddOneOutSample(
                id=f"{prefix}_dom_{idx:05d}",
                items=items,
                odd_index=items.index(odd_item),
                reason_category=f"domain_{maj_key}",
                split_group=f"dom:{maj_key}",
                difficulty="medium",
                context=ctx,
                reason=f"Others are {maj_desc}; '{odd_item}' is from {odd_desc}.",
            )
        )
    return samples


def make_context_switch_samples(
    n_samples: int,
    rng: random.Random,
    prefix: str,
) -> List[OddOneOutSample]:
    samples: List[OddOneOutSample] = []
    for idx in range(n_samples):
        ctx, maj_pool, odd_pool = rng.choice(CONTEXT_PAIRS)
        group_size = rng.choice([4, 5])
        maj_items = rng.sample(maj_pool, min(group_size - 1, len(maj_pool)))
        odd_item = rng.choice(odd_pool)

        items = maj_items + [odd_item]
        rng.shuffle(items)

        samples.append(
            OddOneOutSample(
                id=f"{prefix}_ctx_{idx:05d}",
                items=items,
                odd_index=items.index(odd_item),
                reason_category="context_switch",
                split_group=f"ctx:{ctx}",
                difficulty="hard",
                context=ctx,
                reason=f"Under context '{ctx}', '{odd_item}' does not belong.",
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
    pool = list(range(10, 100))
    primes = [x for x in pool if is_prime(x)]
    composites = [x for x in pool if not is_prime(x)]
    evens = [x for x in pool if x % 2 == 0]
    odds = [x for x in pool if x % 2 == 1]
    mult3 = [x for x in pool if x % 3 == 0]
    non_mult3 = [x for x in pool if x % 3 != 0]
    mult5 = [x for x in pool if x % 5 == 0]
    non_mult5 = [x for x in pool if x % 5 != 0]
    mult7 = [x for x in pool if x % 7 == 0]
    non_mult7 = [x for x in pool if x % 7 != 0]
    squares = [x * x for x in range(4, 10)]  # 16..81
    non_squares = [x for x in pool if x not in squares]

    rule_pools = {
        "even_vs_odd": (evens, odds, "even numbers"),
        "odd_vs_even": (odds, evens, "odd numbers"),
        "mult3_vs_non": (mult3, non_mult3, "multiples of 3"),
        "mult5_vs_non": (mult5, non_mult5, "multiples of 5"),
        "prime_vs_composite": (primes, composites, "prime numbers"),
        "square_vs_non": (squares, non_squares, "perfect squares"),
        "mult7_vs_non": (mult7, non_mult7, "multiples of 7"),
    }

    samples: List[OddOneOutSample] = []
    for idx in range(n_samples):
        rule = rng.choice(rules)
        maj_pool, odd_pool, desc = rule_pools[rule]
        group_size = rng.choice([4, 5])
        maj_nums = rng.sample(maj_pool, min(group_size - 1, len(maj_pool)))
        odd_num = rng.choice(odd_pool)

        items = [str(x) for x in maj_nums + [odd_num]]
        rng.shuffle(items)
        # Use specific rule hint half the time, generic hint half the time
        ctx = desc if rng.random() < 0.50 else "number property"

        samples.append(
            OddOneOutSample(
                id=f"{prefix}_num_{idx:05d}",
                items=items,
                odd_index=items.index(str(odd_num)),
                reason_category=f"numeric_{rule}",
                split_group=f"num:{rule}",
                difficulty="easy" if "even" in rule else "hard",
                context=ctx,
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
    def featurize(samples: List[OddOneOutSample]):
        X_rows, y_rows = [], []
        for s in samples:
            feats = np.stack([_item_surface_features(it) for it in s.items], axis=0)
            rel = feats - feats.mean(axis=0, keepdims=True)
            for i in range(len(s.items)):
                X_rows.append(rel[i])
                y_rows.append(1 if i == s.odd_index else 0)
        return np.array(X_rows), np.array(y_rows)

    X_train, y_train = featurize(train_samples[:10000])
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
    parser = argparse.ArgumentParser(description="Generate TLA Phase 2 multi-domain dataset (v2).")
    parser.add_argument("--out-dir", type=str, default="data/splits/v2_multidomain")
    parser.add_argument("--num-train", type=int, default=50000)
    parser.add_argument("--num-val", type=int, default=2000)
    parser.add_argument("--num-test-familiar", type=int, default=2000)
    parser.add_argument("--num-test-unseen", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    ensure_wordnet()

    all_wn = extract_wordnet_categories()
    wn_keys = sorted(all_wn.keys())
    rng.shuffle(wn_keys)

    unseen_cut = max(20, int(len(wn_keys) * 0.20))
    unseen_wn = {k: all_wn[k] for k in wn_keys[:unseen_cut]}
    seen_wn = {k: all_wn[k] for k in wn_keys[unseen_cut:]}

    seen_num_rules = ["even_vs_odd", "odd_vs_even", "mult3_vs_non", "mult5_vs_non", "prime_vs_composite", "square_vs_non"]
    unseen_num_rules = ["mult7_vs_non"]

    print(
        f"WordNet: {len(seen_wn)} seen / {len(unseen_wn)} unseen | "
        f"Real-world domains: {len(SEEN_DOMAINS)} seen / {len(UNSEEN_DOMAINS)} unseen"
    )

    def build_seen_split(total: int, prefix: str) -> List[OddOneOutSample]:
        n_wn = int(total * 0.55)
        n_dom = int(total * 0.20)
        n_ctx = int(total * 0.10)
        n_num = total - n_wn - n_dom - n_ctx
        split = (
            make_wordnet_samples(seen_wn, n_wn, rng, prefix)
            + make_domain_samples(SEEN_DOMAINS, n_dom, rng, prefix)
            + make_context_switch_samples(n_ctx, rng, prefix)
            + make_numeric_samples(seen_num_rules, n_num, rng, prefix)
        )
        rng.shuffle(split)
        return split

    def build_unseen_split(total: int, prefix: str) -> List[OddOneOutSample]:
        n_wn = int(total * 0.55)
        n_dom = int(total * 0.30)
        n_num = total - n_wn - n_dom
        split = (
            make_wordnet_samples(unseen_wn, n_wn, rng, prefix)
            + make_domain_samples(UNSEEN_DOMAINS, n_dom, rng, prefix)
            + make_numeric_samples(unseen_num_rules, n_num, rng, prefix)
        )
        rng.shuffle(split)
        return split

    train_data = build_seen_split(args.num_train, "train")
    val_data = build_seen_split(args.num_val, "val")
    test_fam = build_seen_split(args.num_test_familiar, "test_fam")
    test_unseen = build_unseen_split(args.num_test_unseen, "test_unseen")

    # Strict zero-leakage check between train and unseen test
    overlap = {s.split_group for s in train_data} & {s.split_group for s in test_unseen}
    assert not overlap, f"Split leakage detected: {overlap}"

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    save_jsonl(train_data, str(out_path / "train.jsonl"))
    save_jsonl(val_data, str(out_path / "val.jsonl"))
    save_jsonl(test_fam, str(out_path / "test_familiar.jsonl"))
    save_jsonl(test_unseen, str(out_path / "test_unseen.jsonl"))

    bias_acc, chance_acc = run_surface_bias_check(train_data, test_unseen)
    print(f"Saved v2 splits to: {out_path}")
    print(
        f"Counts -> train: {len(train_data)}, val: {len(val_data)}, "
        f"test_familiar: {len(test_fam)}, test_unseen: {len(test_unseen)}"
    )
    print(f"Surface-bias check (Unseen Test): {bias_acc:.2%} vs random chance {chance_acc:.2%}")
    if bias_acc > chance_acc + 0.08:
        print("WARNING: Surface bias is elevated (>8% over chance). Inspect generator.")
    else:
        print("PASS: Surface-bias sanity check is clean.")


if __name__ == "__main__":
    main()