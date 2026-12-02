import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from fiveview.anomalyany_cpu import native_region, needs_clip_loss

from fiveview.data import inventory, load_product, transform
from fiveview.geometry import mock_cameras, project, registration_metrics
from fiveview.models import resize_affine
from fiveview.output import save_product
from fiveview.pipeline import run
from fiveview.quality import validate_edit
from fiveview.split import assign, unseen_status
from fiveview.types import Correspondence, Defect, Projection, Rejected


def fixtures(root):
    for serial in range(1, 7):
        for status in ("OK", "NG"):
            folder = root / "audiojack" / "audiojack" / status
            if status == "NG":
                folder /= "HS"
            folder /= f"S{serial:04}"
            folder.mkdir(parents=True)
            code = "" if status == "OK" else "_HS"
            for view in range(1, 6):
                # Independent rasters with asymmetric colors permit testing the output orientation.
                array = np.zeros((96, 96, 3), np.uint8)
                array[:, :48] = 25 + view
                array[:, 48:] = 150 - view
                path = folder / f"audiojack_{serial:04}_{status}{code}_C{view}_20231101000000.jpg"
                Image.fromarray(array).save(path)
                if status == "NG" and view != 5:
                    mask = np.zeros(array.shape[:2], np.uint8)
                    mask[10:15, 10:15] = 255
                    Image.fromarray(mask).save(path.with_suffix(".png"))


class FiveViewTests(unittest.TestCase):
    def test_short_appearance_schedule_skips_unused_clip_loss(self):
        self.assertFalse(needs_clip_loss(4, 0.25))
        self.assertFalse(needs_clip_loss(4, 0.75))
        self.assertTrue(needs_clip_loss(8, 0.5))

    def test_native_region_preserves_pixel_coordinates_at_edge(self):
        mask = np.zeros((128, 192), dtype=bool)
        mask[110:125, 175:191] = True
        left, top, right, bottom = native_region(mask, 64)
        self.assertEqual((left, top, right, bottom), (128, 64, 192, 128))
        self.assertEqual(mask[top:bottom, left:right].sum(), mask.sum())
        mask[0, 0] = True
        with self.assertRaisesRegex(ValueError, "fit entirely"):
            native_region(mask, 64)

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            fixtures(root)
            products, _, stats = inventory(root)
            self.assertEqual(len(products), 12)
            self.assertEqual(stats["classes"]["audiojack"]["ng_views_missing_mask"], 6)
            weights = {"A": 1, "B": 1, "C": 1}
            split = assign(products, 3, weights)
            self.assertEqual(split, assign(list(reversed(products)), 3, weights))
            self.assertEqual(len(split), 6)
            config = {
                "seed": 3, "split_weights": weights, "variants_per_source": 2,
                "classes": {"audiojack": {"codes": {"HS": 1},
                            "target_products": {"A": 3, "B": 3, "C": 3}}},
                "placement": {"policy": "exclude_sample_gt", "radius_fraction": [0.07, 0.08]},
                "flip": {"audiojack": {"C2": True}},
            }
            out = Path(tmp) / "generated"
            result = run(root, out, config, "mock", 9)
            self.assertEqual(result["validated_mock_view_images"], 45)
            self.assertEqual(result["output_resolution"], "original")
            self.assertEqual(result["final_dataset_view_images"], 0)
            dataset = out / "mock"
            records = [json.loads(line) for line in (dataset / "manifest.jsonl").read_text().splitlines()]
            self.assertEqual(len({r["generation_id"] for r in records}), 9)
            self.assertLess(len({r["source_id"] for r in records}), len(records))
            for r in records:
                self.assertFalse(r["eligible_for_final_dataset"])
                self.assertEqual(r["split"], split[r["source_split_key"]])
                self.assertEqual([v["view"] for v in r["views"]], ["C1", "C2", "C3", "C4", "C5"])
                masks = []
                for view in r["views"]:
                    with Image.open(dataset / view["new_mask"]) as raster:
                        self.assertEqual(raster.mode, "L")
                        mask = np.array(raster)
                    masks.append(mask)
                    with Image.open(dataset / view["image"]) as raster:
                        output = np.array(raster, dtype=np.int16)
                    with Image.open(root / view["source_image"]) as raster:
                        original = np.array(raster, dtype=np.int16)
                    delta = np.max(np.abs(output - original), axis=2)
                    np.testing.assert_array_equal(mask, np.where(delta >= 2, 255, 0))
                    self.assertEqual(view["image_label"], int(mask.any()))
                    self.assertEqual(view["horizontal_flip_working"], view["view"] == "C2")
                    for annotation in view["annotations"]:
                        self.assertEqual(annotation["class_id"], 3)
                        x1, y1, x2, y2 = annotation["bbox"]
                        self.assertTrue(mask[y1:y2, x1:x2].any())
                np.testing.assert_array_equal(masks[0], np.roll(masks[1][:, ::-1], -2, axis=1))
                self.assertFalse(masks[-1].any())
                self.assertEqual(r["views"][-1]["visibility"], "occluded")
            with self.assertRaises(NotImplementedError):
                run(root, Path(tmp) / "real", config, "real", 1)
            with self.assertRaisesRegex(ValueError, "Output resolution"):
                run(root, Path(tmp) / "resized", {**config, "output_resolution": 512}, "mock", 1)
            self.assertFalse((Path(tmp) / "real").exists())
            with self.assertRaises(FileExistsError):
                run(root, out, config, "mock", 1)

    def test_existing_annotations_and_unavailable_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            fixtures(root)
            product = next(p for p in inventory(root)[0] if p.code == "HS")
            with self.assertRaises(Rejected):
                load_product(product, {}, allow_ng=True)
            missing_mask = product.captures[4].image.with_suffix(".png")
            Image.new("L", (96, 96)).save(missing_mask)
            product = next(p for p in inventory(root)[0] if p.code == "HS")
            images, old, flips = load_product(product, {"audiojack": {"C2": True}}, allow_ng=True)
            new = np.zeros((96, 96), bool)
            new[15:18, 16:19] = True
            results = [(image, new, gt, "visible", {}) for image, gt in zip(images, old, strict=True)]
            out = Path(tmp) / "output"
            rows = save_product(out, root, product, {
                "split": "A", "generation_id": "g-fixture", "defect_code": "ZW",
            }, results, flips)
            self.assertEqual([a["class_id"] for a in rows[1]["annotations"]], [3, 7])
            self.assertEqual(rows[1]["source_annotations"][0]["bbox"], [10, 10, 15, 15])
            self.assertEqual(rows[1]["new_annotations"][0]["bbox"], [77, 15, 80, 18])
            with Image.open(out / rows[1]["all_mask"]) as mask:
                self.assertEqual(int((np.asarray(mask) > 0).sum()), 34)
            with self.assertRaises(NotImplementedError):
                run(root, out, {"placement": {"policy": "exclude_class_gt"}}, "mock", 1)

    def test_geometry_quality_and_novelty(self):
        image = np.zeros((48, 64, 3), np.uint8)
        cameras = mock_cameras([image] * 5)
        mask = np.zeros((48, 64), bool)
        mask[12:18, 20:28] = True
        defect = Defect(0, mask, "HS", {})
        projections = project(defect, cameras)
        self.assertEqual(projections[4].visibility, "occluded")
        xy = np.array([[20., 12.], [24., 14.]])
        correspondence = Correspondence(xy, xy + [1, 0])
        self.assertEqual(registration_metrics(cameras[0], cameras[1], correspondence)
                         ["median_reprojection_error_px"], 0)
        cameras[-1].confidence[:] = 0
        with self.assertRaises(Rejected):
            project(defect, cameras)
        self.assertTrue(np.array_equal(mask, transform(transform(mask, True), True)))
        affine = resize_affine((48, 64), (24, 32), 3, 4)
        np.testing.assert_allclose(np.linalg.solve(affine, affine @ [22, 14, 1]), [22, 14, 1])
        with self.assertRaises(Rejected):
            validate_edit(image, image, projections[0], np.zeros_like(mask))
        with self.assertRaises(Rejected):
            validate_edit(image, image[::2, ::2], projections[0], np.zeros_like(mask))
        with self.assertRaises(Rejected):
            validate_edit(image, image + 10, Projection(mask, projections[0].anchor_xy, "visible"),
                          np.zeros_like(mask))
        self.assertEqual(unseen_status("QS", "C", {}, {"QS"}),
                         ("unseen_candidate", "held_out_after_AB"))
        history = {"status": "verified_types", "evidence": "checkpoint train manifest",
                   "seen_codes": ["QS"], "excluded_codes": ["HS"]}
        self.assertEqual(unseen_status("QS", "C", history, set())[0], "new_variant_of_seen_type")
        self.assertEqual(unseen_status("HS", "C", history, set())[0], "excluded_training_type")


if __name__ == "__main__":
    unittest.main()
