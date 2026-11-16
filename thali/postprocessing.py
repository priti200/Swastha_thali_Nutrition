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
