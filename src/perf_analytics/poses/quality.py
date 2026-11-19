"""Quality measurements; study-specific exclusion thresholds belong to consumers."""
import numpy as np


def bbox_area_fraction(bbox, image_width, image_height):
    """Unclipped xyxy box area divided by image pixel area (legacy formula)."""
    x1, y1, x2, y2 = bbox
    return float(((x2 - x1) * (y2 - y1)) / (image_width * image_height))


def compute_keypoints_out_of_frame_ratio(keypoints_2d, image_width, image_height, keypoint_indices=None):
    """Fraction outside strict interior; preserve the existing <=0/>=W,H rule."""
    kp = np.asarray(keypoints_2d)
    if keypoint_indices is not None:
        kp = kp[keypoint_indices]
    outside = ((kp[:, 0] <= 0) | (kp[:, 0] >= image_width) |
               (kp[:, 1] <= 0) | (kp[:, 1] >= image_height))
    return float(outside.sum() / len(kp))
