"""Remove repeated SAM masks that survived bounding-box suppression."""
import numpy as np


def mask_nms_indices(masks, scores, threshold=None):
    if threshold is None:
        return np.arange(len(masks), dtype=int)
    if not 0 < threshold <= 1:
        raise ValueError('Mask NMS threshold must be in (0, 1]')
    areas = np.asarray([np.count_nonzero(mask) for mask in masks])
    keep = []
    for index in np.argsort(-np.asarray(scores), kind='stable'):
        if not areas[index]:
            continue
        duplicate = False
        for other in keep:
            intersection = np.count_nonzero(masks[index] & masks[other])
            union = areas[index] + areas[other] - intersection
            if intersection / union > threshold:
                duplicate = True
                break
        if not duplicate:
            keep.append(int(index))
    return np.array(keep, dtype=int)


def fragment_groups(masks, labels, gap_px=5):
    """Group touching regions that received the same dish label.

    Segmentation can split one dish (a salad bowl, kofta balls in gravy) into several
    regions. A crop-based weight model then predicts a full portion for every piece,
    so pieces of one dish must be weighed together. Regions are joined when their
    masks come within ``gap_px`` pixels; "unknown" regions are never joined.
    Returns lists of indices, in order of each group's first region.
    """
    from scipy.ndimage import binary_dilation

    parent = list(range(len(masks)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    structure = np.ones((2 * gap_px + 1, 2 * gap_px + 1), dtype=bool) if gap_px else None
    boxes = []
    for mask in masks:
        ys, xs = np.nonzero(mask)
        boxes.append(None if not len(xs) else (ys.min(), ys.max(), xs.min(), xs.max()))
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            if labels[i] != labels[j] or labels[i] == "unknown" or boxes[i] is None or boxes[j] is None:
                continue
            (ay0, ay1, ax0, ax1), (by0, by1, bx0, bx1) = boxes[i], boxes[j]
            if ay0 > by1 + gap_px or by0 > ay1 + gap_px or ax0 > bx1 + gap_px or bx0 > ax1 + gap_px:
                continue
            # Dilate only the window around both boxes.
            y0, y1 = max(min(ay0, by0) - gap_px, 0), max(ay1, by1) + gap_px + 1
            x0, x1 = max(min(ax0, bx0) - gap_px, 0), max(ax1, bx1) + gap_px + 1
            a = masks[i][y0:y1, x0:x1]
            grown = binary_dilation(a, structure) if structure is not None else a
            if (grown & masks[j][y0:y1, x0:x1]).any():
                parent[root(j)] = root(i)
    groups = {}
    for i in range(len(masks)):
        groups.setdefault(root(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])
