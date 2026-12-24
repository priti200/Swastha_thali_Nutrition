"""Hand-made colour and texture measurements for one food region.

The DINOv2 embedding describes a region in broad terms. Gravies such as kofta curry,
rajma, sambar and tomato soup look alike at that level; they differ in exact colour
(red, orange, brown), in oil shine and in how lumpy the surface is. These features
measure exactly that, inside the region's mask:

colour  - CIELAB mean, spread and percentiles; a coarse a*/b* (red-green, yellow-blue)
          histogram; a saturation-weighted hue histogram; share of vivid and near-white pixels
texture - uniform local binary patterns at two radii (fine and coarse grain), gradient
          strength, local contrast, Laplacian energy, and the share of shiny highlight pixels

Each region is cut to its bounding box and scaled so its longer side is SIDE pixels, so
texture is measured at a similar scale for small and large regions.
"""
import numpy as np
from PIL import Image
from scipy import ndimage

SIDE = 160
MIN_PIXELS = 30

AB_BINS = 5
A_RANGE = (-20.0, 60.0)
B_RANGE = (-10.0, 80.0)
HUE_BINS = 12
LBP_BINS = 10            # 9 uniform patterns (0-8 bits set) + 1 for all non-uniform

NAMES = (
    [f"lab_mean_{c}" for c in "Lab"] + [f"lab_std_{c}" for c in "Lab"]
    + [f"lab_p{p}_{c}" for c in "Lab" for p in (10, 50, 90)]
    + [f"ab_hist_{i}_{j}" for i in range(AB_BINS) for j in range(AB_BINS)]
    + [f"hue_hist_{i}" for i in range(HUE_BINS)]
    + ["vivid_share", "white_share"]
    + [f"lbp1_{i}" for i in range(LBP_BINS)] + [f"lbp3_{i}" for i in range(LBP_BINS)]
    + ["grad_mean", "grad_std", "grad_p90", "local_std_mean", "local_std_p90",
       "laplacian_energy", "shine_share"]
)
SIZE = len(NAMES)


def srgb_to_lab(rgb):
    """uint8 RGB (..., 3) -> CIELAB (D65), L in 0-100."""
    c = rgb.astype(np.float32) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], axis=-1)


def lbp_histogram(gray, mask, radius):
    """Uniform 8-neighbour local binary pattern histogram over the mask (sums to 1)."""
    h, w = gray.shape
    pad = np.pad(gray, radius, mode="edge")
    bits = []
    for k in range(8):
        angle = 2 * np.pi * k / 8
        dy, dx = int(round(-radius * np.sin(angle))), int(round(radius * np.cos(angle)))
        bits.append(pad[radius + dy:radius + dy + h, radius + dx:radius + dx + w] >= gray)
    bits = np.stack(bits)                                   # 8 x H x W
    ones = bits.sum(axis=0)
    changes = (bits != np.roll(bits, 1, axis=0)).sum(axis=0)
    code = np.where(changes <= 2, ones, LBP_BINS - 1)
    hist = np.bincount(code[mask], minlength=LBP_BINS).astype(np.float32)
    return hist / max(hist.sum(), 1)


def _crop(rgb, mask):
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgb, mask = rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    scale = SIDE / max(rgb.shape[:2])
    size = (max(int(round(rgb.shape[1] * scale)), 1), max(int(round(rgb.shape[0] * scale)), 1))
    rgb = np.asarray(Image.fromarray(rgb).resize(size, Image.BILINEAR))
    mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 0
    return rgb, mask


def region_features(rgb, mask):
    """Colour and texture vector (length SIZE) for the masked region of an RGB uint8 image.

    A region with fewer than MIN_PIXELS pixels returns zeros.
    """
    mask = np.asarray(mask, dtype=bool)
    if np.count_nonzero(mask) < MIN_PIXELS:
        return np.zeros(SIZE, dtype=np.float32)
    rgb, mask = _crop(np.asarray(rgb, dtype=np.uint8), mask)
    if np.count_nonzero(mask) < MIN_PIXELS:
        return np.zeros(SIZE, dtype=np.float32)
    lab = srgb_to_lab(rgb)
    px = lab[mask]
    chroma = np.hypot(px[:, 1], px[:, 2])
    hue = (np.degrees(np.arctan2(px[:, 2], px[:, 1])) % 360) / 360

    ab, _, _ = np.histogram2d(px[:, 1], px[:, 2], bins=AB_BINS, range=[A_RANGE, B_RANGE])
    ab = ab.ravel() / max(ab.sum(), 1)
    hue_hist = np.bincount(np.minimum((hue * HUE_BINS).astype(int), HUE_BINS - 1),
                           weights=chroma, minlength=HUE_BINS)
    hue_hist = hue_hist / max(hue_hist.sum(), 1e-6)

    # Texture is measured away from the region edge, where the background would leak in.
    inner = ndimage.binary_erosion(mask, iterations=2)
    if np.count_nonzero(inner) < MIN_PIXELS:
        inner = mask
    gray = lab[..., 0]
    grad = np.hypot(ndimage.sobel(gray, axis=0), ndimage.sobel(gray, axis=1))[inner]
    mean = ndimage.uniform_filter(gray, 5)
    local_std = np.sqrt(np.maximum(ndimage.uniform_filter(gray ** 2, 5) - mean ** 2, 0))[inner]
    laplace = ndimage.laplace(gray)[inner]
    shine = (lab[..., 0] > 85) & (np.hypot(lab[..., 1], lab[..., 2]) < 12)

    out = np.concatenate([
        px.mean(axis=0), px.std(axis=0),
        np.percentile(px, [10, 50, 90], axis=0).T.ravel(),
        ab, hue_hist,
        [np.mean(chroma > 40), np.mean((px[:, 0] > 85) & (chroma < 10))],
        lbp_histogram(gray, inner, 1), lbp_histogram(gray, inner, 3),
        [grad.mean(), grad.std(), np.percentile(grad, 90), local_std.mean(),
         np.percentile(local_std, 90), np.mean(laplace ** 2), shine[inner].mean()],
    ]).astype(np.float32)
    assert out.size == SIZE
    return out


def crop_features(path):
    """Features of a WED training crop, whose background was blacked out."""
    rgb = np.asarray(Image.open(path).convert("RGB"))
    return region_features(rgb, rgb.max(axis=2) > 0)
