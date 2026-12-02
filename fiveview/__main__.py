import argparse
from collections import Counter
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
import tomllib

import numpy as np

from .anomalyany_cpu import (
    AnomalyAnyCPU,
    REVISION as ANOMALYANY_REVISION,
    native_region,
    needs_clip_loss,
)
from .output import png, write_json
from .data import inventory, load_product
from .geometry import registration_metrics
from .models import MASt3RMatching, VGGTGeometry
from .pipeline import run
from .split import assign


def probe_input(args):
    import torch

    if torch.version.cuda is not None:
        raise ValueError("Install the locked CPU-only PyTorch wheel")
    if args.data_root is None:
        raise ValueError("Provide --data-root or REALIAD_DATA_ROOT")
    torch.set_num_threads(args.threads)
    products, _, _ = inventory(args.data_root)
    product = next((p for p in products if p.code == "OK" and (
        args.source_id is None or p.source_id == args.source_id)), None)
    if product is None:
        raise ValueError("No requested normal product with complete C1–C5")
    return product, load_product(product, {})[0][:args.views], torch.__version__


def probe(args):
    product, images, version = probe_input(args)
    if args.source is None or args.weights is None:
        raise ValueError("Provide official local --source and --weights")
    result = {"mode": "real_model_probe", "model": args.model, "device": "cpu",
              "torch": version, "source_id": product.source_id}
    started = monotonic()
    if args.model == "anomalyany":
        return probe_appearance(args, product, images[0], result, started)
    if args.model == "vggt":
        size = args.size if args.size is not None else 518
        cameras = VGGTGeometry(args.source, args.weights, size).infer(images)
        for camera, image in zip(cameras, images, strict=True):
            if (camera.depth.shape != image.shape[:2] or (camera.depth <= 0).any()
                    or not all(np.isfinite(a).all() for a in (
                        camera.extrinsic, camera.intrinsic, camera.depth, camera.confidence))):
                raise ValueError("VGGT produced invalid camera/depth output")
        result["views"] = [c.view for c in product.captures[:args.views]]
        result["depth_shapes"] = [list(c.depth.shape) for c in cameras]
    else:
        size = args.size if args.size is not None else 512
        with redirect_stdout(sys.stderr):
            matcher = MASt3RMatching(args.source, args.weights, size)
        counts = []
        for target in images[1:]:
            matches = matcher.match(images[0], target)
            if len(matches.first_xy) == 0:
                raise ValueError("No valid MASt3R matches")
            counts.append(len(matches.first_xy))
        result.update(views=[c.view for c in product.captures[:args.views]], matches=counts)
    result.update(size=size, seconds=round(monotonic() - started, 2))
    revision = subprocess.run(["git", "-C", str(args.source), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=False)
    result["revision"] = revision.stdout.strip() or None
    with args.weights.open("rb") as checkpoint:
        result["weights_sha256"] = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    return result


def probe_appearance(args, product, image, result, started):
    from PIL import Image

    if None in (args.clip_weights, args.mask, args.output, args.token_index):
        raise ValueError("AnomalyAny requires --clip-weights, --mask, --output and --token-index")
    output = args.output.resolve()
    if args.data_root.resolve() in (output, *output.parents):
        raise ValueError("Output must be outside original data")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    with Image.open(args.mask) as raster:
        mask = np.asarray(raster.convert("L")) > 0
    if mask.shape != image.shape[:2] or not mask.any():
        raise ValueError("Mask must be nonempty and match the C1 source size")
    guide = None
    if args.guide_image is not None:
        with Image.open(args.guide_image) as raster:
            guide = np.asarray(raster.convert("RGB"))
        if guide.shape != image.shape or np.any(guide[~mask] != image[~mask]):
            raise ValueError("Appearance guide must match the original outside the mask")
    item = product.item.replace("_", " ")
    normal = f"a photo of a {item}"
    prompt = args.prompt or f"{normal} with a scratch"
    detailed = args.detailed_prompt or f"{normal} with a visible abrasion on its surface"
    size = 128 if args.size is None else args.size
    if not 0 < args.edit_fraction <= 1:
        raise ValueError("Edit fraction must be in (0, 1]")
    clip_loss = needs_clip_loss(args.steps, args.edit_fraction)
    height, width = mask.shape
    bounds = native_region(mask, size) if args.native_region else (0, 0, width, height)
    left, top, right, bottom = bounds
    region = np.s_[top:bottom, left:right]
    with redirect_stdout(sys.stderr):
        editor = AnomalyAnyCPU(args.source, args.weights, args.clip_weights,
                               variant=args.variant, iterations=args.refinement_iterations,
                               use_clip_loss=clip_loss)
        edited_region = editor.edit(image[region], mask[region], prompt=prompt, normal_prompt=normal,
                                    detailed_prompt=detailed, token_index=args.token_index,
                                    size=size, steps=args.steps, seed=args.seed,
                                    edit_fraction=args.edit_fraction,
                                    guide_image=None if guide is None else guide[region])
    edited = image.copy()
    edited[region] = edited_region
    changed = np.max(np.abs(edited.astype(np.int16) - image.astype(np.int16)), axis=2) >= 2
    if not changed.any() or np.any(edited[~mask] != image[~mask]):
        raise ValueError("Appearance probe failed pixel support checks")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    png(output / "image.png", edited)
    png(output / "guidance-mask.png", mask.astype(np.uint8) * 255)
    report = {**result, "view": "C1", "revision": ANOMALYANY_REVISION,
            "eligible_for_final_dataset": False, "size": size,
            "native_region": args.native_region, "region_xyxy": list(bounds),
            "rgb_resampled": (right - left, bottom - top) != (size, size),
            "steps": args.steps, "refinement_iterations": args.refinement_iterations,
            "edit_fraction": args.edit_fraction,
            "clip_image_guidance": clip_loss,
            "guide_image": str(args.guide_image) if guide is not None else None,
            "seed": args.seed, "prompt": prompt, "detailed_prompt": detailed,
            "token_index": args.token_index, "checkpoint_variant": args.variant,
            "width": image.shape[1], "height": image.shape[0],
            "changed_pixels": int(changed.sum()), "guidance_pixels": int(mask.sum()),
            "output": str(output), "seconds": round(monotonic() - started, 2)}
    write_json(output / "probe.json", report)
    return report


def register(args):
    product, images, version = probe_input(args)
    cameras = VGGTGeometry(args.vggt_source, args.vggt_weights, args.vggt_size).infer(images)
    with redirect_stdout(sys.stderr):
        matcher = MASt3RMatching(args.mast3r_source, args.mast3r_weights, args.mast3r_size)
    results = {}
    for index, target in enumerate(images[1:], 1):
        metrics = registration_metrics(cameras[0], cameras[index], matcher.match(images[0], target))
        median = metrics["median_reprojection_error_px"]
        metrics["passes_diagnostic_thresholds"] = (
            metrics["reprojectable_matches"] >= args.min_matches
            and median is not None and median <= args.max_median_error
        )
        results[product.captures[index].view] = metrics
    return {"mode": "real_model_registration_diagnostic", "source_id": product.source_id,
            "device": "cpu", "torch": version, "anchor_view": "C1", "results": results,
            "min_matches": args.min_matches, "max_median_error_px": args.max_median_error}


def main():
    parser = argparse.ArgumentParser(description="Real-IAD five-view dataset foundation")
    subcommands = parser.add_subparsers(dest="command", required=True)
    commands = {name: subcommands.add_parser(name) for name in ("inventory", "plan", "generate", "probe", "register")}
    for command in commands.values():
        command.add_argument("--data-root", type=Path, default=os.getenv("REALIAD_DATA_ROOT"))
    for name in ("plan", "generate"):
        commands[name].add_argument("--config", type=Path, required=True)
    generate = commands["generate"]
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--mode", choices=["mock", "real"], required=True)
    generate.add_argument("--limit-products", type=int)
    generate.add_argument("--split-plan", type=Path)
    model = commands["probe"]
    model.add_argument("--model", choices=["vggt", "mast3r", "anomalyany"], required=True)
    model.add_argument("--source", type=Path)
    model.add_argument("--weights", type=Path)
    model.add_argument("--size", type=int)
    model.add_argument("--native-region", action="store_true")
    model.add_argument("--clip-weights", type=Path)
    model.add_argument("--mask", type=Path)
    model.add_argument("--guide-image", type=Path)
    model.add_argument("--output", type=Path)
    model.add_argument("--variant")
    model.add_argument("--steps", type=int, default=8)
    model.add_argument("--edit-fraction", type=float, default=0.5)
    model.add_argument("--refinement-iterations", type=int, default=1)
    model.add_argument("--seed", type=int, default=42)
    model.add_argument("--prompt")
    model.add_argument("--detailed-prompt")
    model.add_argument("--token-index", type=int)
    registration = commands["register"]
    for command in (model, registration):
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--views", type=int, choices=range(2, 6), default=5)
        command.add_argument("--source-id")
    for name, size in (("vggt", 224), ("mast3r", 512)):
        registration.add_argument(f"--{name}-source", type=Path, required=True)
        registration.add_argument(f"--{name}-weights", type=Path, required=True)
        registration.add_argument(f"--{name}-size", type=int, default=size)
    registration.add_argument("--min-matches", type=int, default=16)
    registration.add_argument("--max-median-error", type=float, default=8.0)
    args = parser.parse_args()
    try:
        if args.command == "probe":
            report = probe(args)
        elif args.command == "register":
            report = register(args)
        elif args.data_root is None:
            parser.error("Provide --data-root or REALIAD_DATA_ROOT")
        elif args.command == "inventory":
            _, _, report = inventory(args.data_root)
        else:
            with args.config.open("rb") as config_file:
                config = tomllib.load(config_file)
            if args.command == "plan":
                products, _, _ = inventory(args.data_root)
                groups = assign(products, config["seed"], config["split_weights"])
                capacity = Counter(
                    (groups[p.split_key], p.item, "normal" if p.code == "OK" else "defective")
                    for p in products
                )
                report = {
                    "seed": config["seed"], "split_weights": config["split_weights"],
                    "source_splits": groups,
                    "capture_sets": {"/".join(key): n for key, n in sorted(capacity.items())},
                }
            else:
                frozen = None
                if args.split_plan is not None:
                    frozen = json.loads(args.split_plan.read_text(encoding="utf-8"))["source_splits"]
                report = run(args.data_root, args.output, config, args.mode, args.limit_products, frozen)
    except (ValueError, NotImplementedError, OSError, RuntimeError, ImportError, KeyError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
