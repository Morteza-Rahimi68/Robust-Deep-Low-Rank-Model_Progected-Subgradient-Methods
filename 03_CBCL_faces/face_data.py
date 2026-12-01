"""Load MIT CBCL 19x19 face images from data/face/*.pgm.

Each column of the returned matrix is one vectorized face image.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def load_cbcl_faces(folder_path, n_faces=500, corruption=0.10, seed=42):
    """Return (X_observed, X_clean, image_shape).

    Parameters
    ----------
    folder_path : str or Path
        Folder containing CBCL training face .pgm files.
    n_faces : int or None
        Number of images to select. None uses every available image.
    corruption : float in [0, 1]
        Probability that a pixel is replaced by 0 or 1 (salt-and-pepper).
    seed : int
        Random seed for selecting images and adding corruption.

    The clean data are used only for evaluation, not for optimization.
    """
    if not 0 <= corruption <= 1:
        raise ValueError("corruption must lie between 0 and 1")

    folder_path = Path(folder_path)
    if not folder_path.is_dir():
        raise FileNotFoundError(f"Face-image folder not found: {folder_path}")

    files = sorted(folder_path.glob("*.pgm"))
    if not files:
        raise FileNotFoundError(f"No .pgm images found in: {folder_path}")

    if n_faces is None:
        n_faces = len(files)
    if not isinstance(n_faces, int) or isinstance(n_faces, bool) or not 1 <= n_faces <= len(files):
        raise ValueError(f"n_faces must be an integer between 1 and {len(files)}")

    rng = np.random.default_rng(seed)
    selected = rng.choice(len(files), size=n_faces, replace=False)

    # 19 x 19 pixels per image; one image in each column.
    X_clean = np.empty((19 * 19, n_faces), dtype=np.float64)
    for j, index in enumerate(selected):
        with Image.open(files[index]) as image:
            if image.size != (19, 19):
                raise ValueError(f"Expected 19x19 image, found {image.size}: {files[index]}")
            pixels = np.asarray(image.convert("L"), dtype=np.float64) / 255.0
        X_clean[:, j] = pixels.reshape(-1)

    # Add independently sampled salt-and-pepper corruption.
    X_observed = X_clean.copy()
    mask = rng.random(X_observed.shape) < corruption
    X_observed[mask] = rng.integers(0, 2, size=mask.sum())

    return X_observed, X_clean, (19, 19)


def show_faces(X_clean, X_observed, image_shape=(19, 19), count=6):
    """Show original faces in the top row and corrupted faces below."""
    count = min(count, X_clean.shape[1])
    fig, axes = plt.subplots(2, count, figsize=(2 * count, 4), squeeze=False)

    for j in range(count):
        axes[0, j].imshow(X_clean[:, j].reshape(image_shape), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[1, j].imshow(X_observed[:, j].reshape(image_shape), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        for i in range(2):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    axes[0, 0].set_ylabel("Clean", fontsize=12)
    axes[1, 0].set_ylabel("Corrupted", fontsize=12)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    # The path is relative to this Python file, not the terminal directory.
    project_folder = Path(__file__).resolve().parent
    face_folder = project_folder / "data" / "face"

    X_observed, X_clean, image_shape = load_cbcl_faces(
        face_folder, n_faces=500, corruption=0.10, seed=42
    )

    print("Clean matrix:", X_clean.shape)
    print("Corrupted matrix:", X_observed.shape)
    print("Image shape:", image_shape)
    print("Clean pixel range:", (X_clean.min(), X_clean.max()))
    print("Observed pixel range:", (X_observed.min(), X_observed.max()))

    fig = show_faces(X_clean, X_observed, image_shape)
    output_path = project_folder / "faces_preview.pdf"
    fig.savefig(output_path, dpi=200)
    print("Saved preview:", output_path)
    plt.show()
