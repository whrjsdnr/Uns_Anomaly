from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
import json
import os
from tempfile import TemporaryDirectory

import numpy as np

from .appearance import MockAppearance, transport
from .data import inventory, load_product
from .defects import mock_surface, select_defect
from .geometry import mock_cameras, project
from .output import save_product, write_coco, write_json
from .quality import validate_edit
from .split import SPLITS, assign, stable_seed, unseen_status
from .types import Rejected, CODES


def preflight(config, mode):
    if config.get("device", "cpu") != "cpu":
        raise ValueError("This environment supports only device=cpu")
    if config.get("output_resolution", "original") != "original":
        raise ValueError("Output resolution must be original for each source view")
    if config["placement"]["policy"] == "exclude_class_gt":
        raise NotImplementedError("Class-wide GT exclusion requires cross-product registration")
    if mode == "real":
        raise NotImplementedError(
            "Real five-view export requires validated surface registration and projected defect GT; "
            "use the standalone AnomalyAny CPU probe for C1 appearance"
        )
    if mode != "mock":
        raise ValueError("Explicit real or mock mode required")


def run(root: Path, destination: Path, config: dict, mode: str, limit: int | None, frozen=None):
    preflight(config, mode)
    if limit is not None and limit <= 0:
        raise ValueError("Limit must be a positive product count")
    destination = destination.resolve()
    if destination == root.resolve() or root.resolve() in destination.parents:
        raise ValueError("Output must be outside original data")
    products, observed, stats = inventory(root)
    splits = assign(products, config["seed"], config["split_weights"])
    if frozen is not None:
        if set(frozen) != set(splits) or set(frozen.values()) - set(SPLITS):
            raise ValueError("Frozen plan must identify exactly the current source groups and A/B/C")
        splits = frozen
    rules = config["classes"]
    reserved = set(config.get("reserved_for_c", []))
    if not reserved.issubset(CODES):
        raise ValueError("Unknown reserved defect type")
    variants = config.get("variants_per_source", 1)
    if type(variants) is not int or variants < 1:
        raise ValueError("variants_per_source must be a positive integer")
    for item, rule in rules.items():
        if item not in observed or not rule["codes"] or set(rule["codes"]) - observed[item]:
            raise ValueError(f"{item}: configured types must match observed source labels")
        if any(not np.isfinite(weight) or weight <= 0 for weight in rule["codes"].values()):
            raise ValueError(f"{item}: code weights must be finite positive numbers")
        if set(rule["target_products"]) != set(SPLITS) or any(
            type(n) is not int or n < 0 for n in rule["target_products"].values()
        ):
            raise ValueError(f"{item}: provide nonnegative integer product goals for A/B/C")
    if not rules:
        raise ValueError("At least one observed class must be configured")
    jobs = defaultdict(list)
    for product in products:
        split = splits[product.split_key]
        if product.item not in rules:
            continue
        if product.code == "OK" or (config.get("allow_ng", False)
                                    and (split == "C" or product.code not in reserved)):
            jobs[split, product.item].append(product)
    for eligible in jobs.values():
        eligible.sort(key=lambda p: (stable_seed(config["seed"], p.source_id), p.source_id))
    targets = {(s, item): rule["target_products"][s] for item, rule in rules.items() for s in SPLITS}
    parent = destination.parent
    parent.mkdir(parents=True, exist_ok=True)
    # The staging folder is on the destination filesystem and is never advertised as a dataset.
    lock = parent / f".{destination.name}.lock"
    os.mkdir(lock)
    try:
        if destination.exists():
            raise FileExistsError(f"Output already exists: {destination}")
        with TemporaryDirectory(prefix=".fiveview-", dir=parent) as temp:
            staging = Path(temp) / destination.name
            staging.mkdir()
            out = staging / "mock"
            out.mkdir()
            report = generate(out, root, config, jobs, targets, reserved, limit)
            write_json(out / "inventory.json", stats)
            write_json(out / "source_splits.json", splits)
            write_json(out / "run.json", report)
            os.rename(staging, destination)
    finally:
        lock.rmdir()
    return report


def generate(out, root, config, jobs, targets, reserved, limit):
    accepted = []
    counts = Counter()
    rejected = Counter()
    distribution = Counter()
    unavailable = {}
    with ExitStack() as stack:
        manifest = stack.enter_context((out / "manifest.jsonl").open("w", encoding="utf-8"))
        failures = stack.enter_context((out / "rejected.jsonl").open("w", encoding="utf-8"))
        for (split, item), target in sorted(targets.items()):
            sources = jobs[split, item]
            rule = config["classes"][item]
            codes = sorted(code for code in rule["codes"] if split == "C" or code not in reserved)
            if target and not codes:
                unavailable[f"{split}/{item}"] = "no permitted defect codes"
                continue
            if not target:
                continue
            weights = np.array([rule["codes"][code] for code in codes], dtype=float)
            weights /= weights.sum()
            for variant in range(config.get("variants_per_source", 1)):
                if counts[split, item] >= target or (limit is not None and len(accepted) >= limit):
                    break
                for product in sources:
                    if counts[split, item] >= target or (limit is not None and len(accepted) >= limit):
                        break
                    seed = stable_seed(config["seed"], product.source_id, variant)
                    rng = np.random.default_rng(seed)
                    code = str(rng.choice(codes, p=weights))
                    novelty, scope = unseen_status(code, split, config.get("training_history", {}), reserved)
                    record = {
                        "mode": "mock", "eligible_for_final_dataset": False,
                        "source_id": product.source_id, "source_split_key": product.split_key,
                        "category": item, "source_code": product.code,
                        "source_product_label": int(product.code != "OK"),
                        "generation_id": f"g{seed:016x}", "variant": variant, "seed": seed,
                        "defect_code": code, "split": split, "novelty": novelty,
                        "evaluation_scope": scope, "product_label": 1,
                    }
                    try:
                        defect, results, flips = prepare_product(config, product, record, rng)
                    except (Rejected, OSError) as exc:
                        rejected[split, item] += 1
                        failures.write(json.dumps({**record, "reason": str(exc)}) + "\n")
                        continue
                    record.update(anchor_view="C1", parameters=defect.parameters,
                                  views=save_product(out, root, product, record, results, flips))
                    counts[split, item] += 1
                    distribution[split, item, code] += 1
                    accepted.append(record)
                    manifest.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    write_coco(out, accepted)
    versions = {"geometry": "analytic-fixture-v1", "matching": "not_used_in_fixture",
                "appearance": "pixel-delta-fixture-v1"}
    return {
        "mode": "mock", "eligible_for_final_dataset": False, "output_resolution": "original",
        "source_root": str(root.resolve()), "config": config, "backend_versions": versions,
        "limit_products": limit, "accepted_products": len(accepted),
        "validated_mock_view_images": 5 * len(accepted), "final_dataset_view_images": 0,
        "defect_distribution": {"/".join(key): count for key, count in sorted(distribution.items())},
        "unavailable": unavailable,
        "quotas": {f"{s}/{item}": {"target_products": target, "mock_passed": counts[s, item],
                                   "shortfall": target - counts[s, item],
                                   "rejected_attempts": rejected[s, item],
                                   "eligible_sources_before_qc": len(jobs[s, item])}
                   for (s, item), target in sorted(targets.items())},
    }


def prepare_product(config, product, record, rng):
    images, old_gt, flips = load_product(product, config.get("flip", {}),
                                         allow_ng=config.get("allow_ng", False))
    policy = config["placement"]["policy"]
    defect = select_defect(record["defect_code"], rng, mock_surface(images[0]), old_gt[0],
                           policy, config["placement"])
    projections = project(defect, mock_cameras(images), **config.get("projection", {}))
    edited_anchor = MockAppearance().edit_anchor(images[0], defect, record["seed"])
    results = []
    for source, generated, projection, old in zip(
        images, transport(images, edited_anchor, defect, projections), projections, old_gt, strict=True
    ):
        new, metrics = validate_edit(source, generated, projection, old,
                                     **config.get("quality", {}),
                                     exclude_old=product.code != "OK")
        results.append((generated, new, old, projection.visibility, metrics))
    return defect, results, flips
