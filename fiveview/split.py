"""Build a complete source-group split before selecting generation jobs."""
from collections import defaultdict
from hashlib import sha256
import math

SPLITS = ("A", "B", "C")


def stable_seed(*parts):
    return int.from_bytes(sha256(repr(parts).encode()).digest()[:8], "big")


def assign(products, seed, weights):
    if set(weights) != set(SPLITS) or any(
        not math.isfinite(x) or x < 0 for x in weights.values()
    ) or sum(weights.values()) <= 0:
        raise ValueError("A/B/C split weights must be finite, nonnegative and not all zero")
    by_item = defaultdict(set)
    for product in products:
        by_item[product.item].add(product.split_key)
    result = {}
    for keys in by_item.values():
        ordered = sorted(keys, key=lambda key: (stable_seed(seed, key), key))
        exact = {s: len(ordered) * weights[s] / sum(weights.values()) for s in SPLITS}
        counts = {s: int(exact[s]) for s in SPLITS}
        remaining = len(ordered) - sum(counts.values())
        for split in sorted(SPLITS, key=lambda s: -(exact[s] - counts[s]))[:remaining]:
            counts[split] += 1
        offset = 0
        for split in SPLITS:
            stop = offset + counts[split]
            result.update(dict.fromkeys(ordered[offset:stop], split))
            offset = stop
    return result


def unseen_status(code, split, history, reserved):
    modes = {"excluded_types", "verified_types"}
    scope = "held_out_after_AB" if split == "C" and code in reserved else (
        "variant_generalization" if split == "C" else "development"
    )
    if not history.get("evidence") or history.get("status") not in modes:
        return "unseen_candidate", scope
    seen = set(history.get("seen_codes", []))
    excluded = set(history.get("excluded_codes", []))
    if code in seen:
        return "new_variant_of_seen_type", scope
    if code in excluded and not seen.intersection(excluded):
        return "excluded_training_type", scope
    return "unseen_candidate", scope
