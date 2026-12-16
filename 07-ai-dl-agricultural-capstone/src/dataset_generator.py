"""Generate the images_dataSAT satellite imagery dataset for agricultural vs non-agricultural land classification."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
from PIL import Image


def _generate_agri_patch(rng: np.random.Generator, size: int = 64) -> np.ndarray:
    """Synthesize a 64x64 RGB satellite patch resembling agricultural crop fields."""
    img = np.zeros((size, size, 3), dtype=np.float32)
    # Base lush green / olive / ochre crop palette
    base_g = rng.uniform(95, 165)
    base_r = rng.uniform(45, 95)
    base_b = rng.uniform(25, 65)
    img[:, :, 0] = base_r
    img[:, :, 1] = base_g
    img[:, :, 2] = base_b

    # Periodic crop row stripes (angled or horizontal/vertical)
    coords = np.arange(size, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)
    angle = rng.uniform(0, np.pi)
    freq = rng.uniform(0.35, 0.75)
    proj = xx * np.cos(angle) + yy * np.sin(angle)
    stripes = 18.0 * np.sin(proj * freq + rng.uniform(0, 2 * np.pi))
    img[:, :, 0] += stripes * 0.6
    img[:, :, 1] += stripes * 1.1
    img[:, :, 2] += stripes * 0.3

    # Optional field parcel divider
    if rng.random() < 0.7:
        split = int(rng.integers(16, size - 16))
        if rng.random() < 0.5:
            img[split:, :, 1] *= rng.uniform(0.78, 1.15)
            img[split:, :, 0] *= rng.uniform(0.85, 1.2)
        else:
            img[:, split:, 1] *= rng.uniform(0.78, 1.15)
            img[:, split:, 0] *= rng.uniform(0.85, 1.2)

    noise = rng.normal(0, 6.0, size=(size, size, 3))
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img


def _generate_non_agri_patch(rng: np.random.Generator, size: int = 64) -> np.ndarray:
    """Synthesize a 64x64 RGB satellite patch resembling urban, water, or barren terrain."""
    kind = rng.choice(["urban", "water", "barren"])
    img = np.zeros((size, size, 3), dtype=np.float32)

    if kind == "urban":
        # Concrete gray/slate with rectangular building roofs and road grids
        base = rng.uniform(90, 145)
        img[:, :, :] = base + rng.normal(0, 8, size=(size, size, 3))
        for _ in range(int(rng.integers(5, 12))):
            x0, y0 = int(rng.integers(0, size - 12)), int(rng.integers(0, size - 12))
            w, h = int(rng.integers(6, 16)), int(rng.integers(6, 16))
            roof = rng.uniform(130, 210, size=(3,))
            img[y0 : y0 + h, x0 : x0 + w] = roof
        # Dark road line
        road = int(rng.integers(8, size - 8))
        img[road : road + 3, :] = rng.uniform(40, 65)
    elif kind == "water":
        # Deep blue/teal river or lake
        img[:, :, 0] = rng.uniform(15, 45)
        img[:, :, 1] = rng.uniform(55, 105)
        img[:, :, 2] = rng.uniform(120, 195)
        coords = np.arange(size, dtype=np.float32)
        xx, yy = np.meshgrid(coords, coords)
        ripples = 8.0 * np.sin(xx * 0.4 + yy * 0.2)
        img[:, :, 2] += ripples
    else:
        # Barren / rocky / sandy terrain
        img[:, :, 0] = rng.uniform(135, 195)
        img[:, :, 1] = rng.uniform(115, 165)
        img[:, :, 2] = rng.uniform(85, 130)

    noise = rng.normal(0, 7.0, size=(size, size, 3))
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img


def ensure_dataset(base_dir: str | Path = "./images_dataSAT", samples_per_class: int = 200, seed: int = 42) -> Path:
    """Create images_dataSAT/class_0_non_agri and class_1_agri if not already populated."""
    base_path = Path(base_dir)
    non_agri_dir = base_path / "class_0_non_agri"
    agri_dir = base_path / "class_1_agri"
    non_agri_dir.mkdir(parents=True, exist_ok=True)
    agri_dir.mkdir(parents=True, exist_ok=True)

    existing_0 = list(non_agri_dir.glob("*.png"))
    existing_1 = list(agri_dir.glob("*.png"))
    if len(existing_0) >= samples_per_class and len(existing_1) >= samples_per_class:
        return base_path

    rng = np.random.default_rng(seed)
    for idx in range(samples_per_class):
        arr0 = _generate_non_agri_patch(rng, size=64)
        Image.fromarray(arr0).save(non_agri_dir / f"non_agri_{idx:04d}.png")

        arr1 = _generate_agri_patch(rng, size=64)
        Image.fromarray(arr1).save(agri_dir / f"agri_{idx:04d}.png")

    return base_path


if __name__ == "__main__":
    out = ensure_dataset(
        base_dir=Path(__file__).resolve().parent.parent / "images_dataSAT",
        samples_per_class=200,
        seed=42,
    )
    n0 = len(os.listdir(out / "class_0_non_agri"))
    n1 = len(os.listdir(out / "class_1_agri"))
    print(f"Dataset ready at {out}: class_0_non_agri={n0}, class_1_agri={n1}")
