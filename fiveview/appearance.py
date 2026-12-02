"""Render once on the anchor and transport the edit to visible surface points."""
import numpy as np


class MockAppearance:
    def edit_anchor(self, image, defect, seed):
        # Deliberately artificial pixel changes for alignment/visibility regression checks.
        out = image.copy()
        pixels = image[defect.mask].astype(np.int16)
        rng = np.random.default_rng(seed)
        amplitude = rng.integers(max(1, defect.parameters["strength"] // 2),
                                 defect.parameters["strength"] + 1, (len(pixels), 1))
        out[defect.mask] = np.clip(pixels + np.where(pixels < 128, amplitude, -amplitude), 0, 255)
        return out


def transport(images, anchor_edited, defect, projections):
    anchor = images[defect.anchor_view]
    delta = anchor_edited.astype(np.int16) - anchor.astype(np.int16)
    results = []
    for image, projection in zip(images, projections, strict=True):
        out = image.copy()
        x, y = projection.anchor_xy[projection.mask].T
        out[projection.mask] = np.clip(image[projection.mask].astype(np.int16) + delta[y, x], 0, 255)
        results.append(out)
    return results
