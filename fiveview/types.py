from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

VIEWS = ("C1", "C2", "C3", "C4", "C5")
CODES = ("AK", "BX", "CH", "HS", "PS", "QS", "YW", "ZW")


class Rejected(ValueError):
    """Sample is unsuitable for export."""


@dataclass(frozen=True)
class Capture:
    view: str
    image: Path
    gt: Path | None


@dataclass(frozen=True)
class Product:
    item: str
    serial: str
    code: str
    timestamp: str
    captures: tuple[Capture, ...]

    @property
    def source_id(self):
        return f"{self.item}/{self.code}/S{self.serial}/{self.timestamp}"

    @property
    def split_key(self):
        return f"{self.item}/S{self.serial}"


@dataclass(frozen=True)
class Camera:
    # OpenCV world-to-camera [R|t], pixel intrinsics, positive camera-space z.
    extrinsic: np.ndarray
    intrinsic: np.ndarray
    depth: np.ndarray
    confidence: np.ndarray


@dataclass(frozen=True)
class Correspondence:
    first_xy: np.ndarray
    second_xy: np.ndarray


@dataclass(frozen=True)
class Defect:
    anchor_view: int
    mask: np.ndarray
    code: str
    parameters: dict


@dataclass(frozen=True)
class Projection:
    mask: np.ndarray
    anchor_xy: np.ndarray  # HxWx2, -1 for outside mask
    visibility: str


class GeometryBackend(Protocol):
    def infer(self, images: list[np.ndarray]) -> list[Camera]: ...


class MatchingBackend(Protocol):
    def match(self, first: np.ndarray, second: np.ndarray) -> Correspondence: ...


class AppearanceBackend(Protocol):
    def edit_anchor(self, image: np.ndarray, defect: Defect, seed: int) -> np.ndarray: ...
