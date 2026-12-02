import numpy as np
from PIL import Image, ImageDraw

from .types import Defect, Rejected


def select_defect(code, rng, surface, old_gt, policy, options):
    if policy == "exclude_class_gt":
        raise NotImplementedError("Class-wide GT exclusion needs cross-product surface registration")
    if policy not in ("surface_random", "exclude_sample_gt"):
        raise ValueError(f"Unknown placement policy: {policy}")
    height, width = surface.shape
    radius_min, radius_max = options.get("radius_fraction", [0.012, 0.027])
    count_min, count_max = options.get("count", [1, 2])
    strength_min, strength_max = options.get("strength", [45, 100])
    if not (0 < radius_min <= radius_max < 0.2 and 1 <= count_min <= count_max
            and 1 <= strength_min <= strength_max <= 255):
        raise ValueError("Invalid defect variation range")
    available = surface.copy()
    if policy == "exclude_sample_gt":
        available &= ~old_gt
    ys, xs = np.nonzero(available)
    if not len(xs):
        raise Rejected("No eligible product surface")
    mask = np.zeros_like(surface)
    components = []
    for _ in range(int(rng.integers(count_min, count_max + 1))):
        for _ in range(40):
            point = rng.integers(len(xs))
            x, y = int(xs[point]), int(ys[point])
            rx = max(1, round(min(width, height) * rng.uniform(radius_min, radius_max)))
            ry = max(1, round(rx * rng.uniform(0.12 if code == "HS" else 0.4,
                                               0.35 if code == "HS" else 1.3)))
            angle = float(rng.uniform(0, 2 * np.pi))
            if x - rx * 2 < 0 or x + rx * 2 >= width or y - rx * 2 < 0 or y + rx * 2 >= height:
                continue
            vertices = []
            for step in range(12):
                t = step * np.pi / 6
                u, v = rx * np.cos(t), ry * np.sin(t)
                scale = rng.uniform(0.8, 1.1)
                vertices.append((round(x + scale * (u * np.cos(angle) - v * np.sin(angle))),
                                 round(y + scale * (u * np.sin(angle) + v * np.cos(angle)))))
            raster = Image.new("1", (width, height))
            ImageDraw.Draw(raster).polygon(vertices, fill=1)
            component = np.asarray(raster)
            if component.any() and not (component & (~available | mask)).any():
                mask |= component
                components.append({"center_xy": [x, y], "radius_xy": [rx, ry],
                                   "angle_rad": angle, "outline_xy": vertices})
                break
        else:
            raise Rejected("Could not place all defect components on eligible surface")
    return Defect(0, mask, code, {
        "components": components, "count": len(components),
        "strength": int(rng.integers(strength_min, strength_max + 1)),
    })


def mock_surface(image):
    height, width = image.shape[:2]
    surface = np.zeros((height, width), dtype=bool)
    surface[height // 4:height * 3 // 4, width // 4:width * 3 // 4] = True
    return surface
