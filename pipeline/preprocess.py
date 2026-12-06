"""Shared preprocessing: tissue masking, Macenko stain normalisation, tiling.

These are the three standard first steps of any H&E pipeline:
  1. Tissue mask  - ignore white background / glass (Otsu on saturation).
  2. Stain norm   - map every image's H&E colours onto one reference image, so
                    the model does not learn scanner / lab colour differences.
  3. Tiling       - cut the image into fixed-size patches for the backbone.
"""
import cv2
import numpy as np


def tissue_mask(rgb: np.ndarray, min_sat: int = 20) -> np.ndarray:
    """Boolean mask of tissue pixels.

    H&E tissue is coloured (pink/purple) while background is white or grey,
    so Otsu thresholding on the HSV saturation channel separates them well.
    `min_sat` guards against Otsu picking a silly threshold on all-tissue images.
    """
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
    sat = cv2.GaussianBlur(sat, (5, 5), 0)
    thr, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = sat > max(thr, min_sat)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return mask.astype(bool)


class StainNormalizer:
    """Macenko normalisation (via torchstain) fitted to one reference image."""

    def __init__(self, reference_rgb: np.ndarray):
        import torchstain  # optional dependency

        self._norm = torchstain.normalizers.MacenkoNormalizer(backend="numpy")
        self._norm.fit(reference_rgb)
        self.failures = 0

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        try:
            out, _, _ = self._norm.normalize(I=rgb, stains=False)
            return np.clip(out, 0, 255).astype(np.uint8)
        except Exception:
            # Macenko's eigen-decomposition fails on images with too little
            # stained tissue; fall back to the raw image and count it.
            self.failures += 1
            return rgb



class RobustMacenko:
    """Macenko normalisation (numpy) that also returns per-pixel stain amounts.

    Same algorithm as torchstain's, with two safeguards that matter when every
    pixel is measured: eigenvector signs are fixed (optical-density vectors are
    positive), and hematoxylin is always the stain that absorbs more RED light.
    torchstain decides the order with a heuristic that can flip on some images,
    which swaps the stains and inverts the colours.

    __call__(rgb) -> (normalised rgb, hematoxylin amount, eosin amount); the
    amounts are rescaled to the reference's range, so they compare across images.
    """

    def __init__(self, reference_rgb: np.ndarray, Io: float = 240, alpha: float = 1, beta: float = 0.15):
        self.Io, self.alpha, self.beta = Io, alpha, beta
        self.HERef, self.maxCRef = self._stain_matrix(reference_rgb)
        self.failures = 0

    def _od(self, rgb):
        return -np.log((rgb.reshape(-1, 3).astype(float) + 1) / self.Io)

    def _stain_matrix(self, rgb):
        od = self._od(rgb)
        odhat = od[~np.any(od < self.beta, axis=1)]  # drop near-transparent pixels
        if len(odhat) < 100:
            raise ValueError("too little stained tissue")
        _, vecs = np.linalg.eigh(np.cov(odhat.T))
        v = vecs[:, 1:3]  # plane of the two largest eigenvectors
        t = odhat @ v
        phi = np.arctan2(t[:, 1], t[:, 0])
        lo, hi = np.percentile(phi, [self.alpha, 100 - self.alpha])
        a, b = v @ [np.cos(lo), np.sin(lo)], v @ [np.cos(hi), np.sin(hi)]
        a, b = a * np.sign(a.sum()), b * np.sign(b.sum())
        he = np.stack([a, b], 1) if a[0] >= b[0] else np.stack([b, a], 1)
        he = he / np.linalg.norm(he, axis=0)
        c = np.linalg.lstsq(he, od.T, rcond=None)[0]
        maxc = np.percentile(c, 99, axis=1)
        if np.any(he < -0.05) or np.any(maxc <= 0):
            raise ValueError("degenerate stain estimate")
        return he, maxc

    def estimate(self, rgb: np.ndarray, max_pixels: int = 2_000_000):
        """Stain vectors + 99th-percentile amounts of one image. Large images
        (whole-slide regions) are subsampled; the estimate is a statistic."""
        flat = rgb.reshape(-1, 3)
        if len(flat) > max_pixels:
            flat = flat[:: len(flat) // max_pixels + 1]
        try:
            return self._stain_matrix(flat)
        except Exception:
            self.failures += 1  # too little tissue: unmix with the reference's vectors
            return self.HERef, self.maxCRef

    def apply(self, rgb: np.ndarray, he, maxc, rgb_out: bool = True):
        """Normalise `rgb` (any crop of the image `he, maxc` came from)."""
        h, w = rgb.shape[:2]
        scale = (self.maxCRef / np.maximum(maxc, 1e-6)).astype(np.float32)
        od = -np.log((rgb.reshape(-1, 3).astype(np.float32) + 1) / np.float32(self.Io))
        c = (np.linalg.pinv(he).astype(np.float32) * scale[:, None]) @ od.T
        out = None
        if rgb_out:
            out = np.clip(self.Io * np.exp(-(self.HERef.astype(np.float32) @ c)), 0, 255)
            out = out.T.reshape(h, w, 3).astype(np.uint8)
        return out, c[0].reshape(h, w), c[1].reshape(h, w)

    def __call__(self, rgb: np.ndarray):
        return self.apply(rgb, *self.estimate(rgb))


def tile_coords(h: int, w: int, size: int, stride: int | None = None) -> list[tuple[int, int]]:
    """Top-left (y, x) of every full tile on a regular grid."""
    stride = stride or size
    return [(y, x) for y in range(0, h - size + 1, stride) for x in range(0, w - size + 1, stride)]


def tissue_tiles(rgb: np.ndarray, size: int = 224, min_tissue: float = 0.25):
    """Tiles that are at least `min_tissue` tissue. Falls back to all tiles
    if none pass, so every image contributes at least something."""
    mask = tissue_mask(rgb)
    coords = tile_coords(*rgb.shape[:2], size)
    keep = [(y, x) for y, x in coords if mask[y:y + size, x:x + size].mean() >= min_tissue]
    keep = keep or coords
    return [rgb[y:y + size, x:x + size] for y, x in keep], keep
