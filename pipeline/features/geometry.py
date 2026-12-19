"""Pure geometric landmark helpers (EAR, MAR, 5-point iris centroid, monochrome frame detection)."""
from typing import List, Optional
import numpy as np

from utils.landmarks import (
    LEFT_IRIS_CENTER,
    LEFT_IRIS_RING,
    MAR_HORIZONTAL,
    MAR_VERTICAL_PAIRS,
    RIGHT_IRIS_CENTER,
    RIGHT_IRIS_RING,
)


def _dist(p1: np.ndarray, p2: np.ndarray) -> float:
    """Euclidean distance between two points."""
    return float(np.linalg.norm(p1 - p2))


def is_monochrome_frame(frame: Optional[np.ndarray]) -> bool:
    """Check if input frame is single-channel grayscale or monochrome NIR."""
    if frame is None or frame.size == 0:
        return True
    if frame.ndim == 2:
        return True
    if frame.ndim == 3:
        if frame.shape[2] == 1:
            return True
        if frame.shape[0] == 0 or frame.shape[1] == 0:
            return True
        if frame.shape[2] == 3:
            sub = frame[::16, ::16]
            if sub.size == 0:
                return True
            diff1 = np.abs(sub[:, :, 0].astype(np.int16) - sub[:, :, 1].astype(np.int16))
            diff2 = np.abs(sub[:, :, 1].astype(np.int16) - sub[:, :, 2].astype(np.int16))
            return bool(np.max(diff1) < 4 and np.max(diff2) < 4)
    return False


def compute_ear(landmarks: np.ndarray, indices: list) -> float:
    """Compute Eye Aspect Ratio (Soukupová & Čech 2016).

    EAR = (||P2-P6|| + ||P3-P5||) / (2 * ||P1-P4||)
    """
    p1, p2, p3, p4, p5, p6 = [landmarks[i, :2] for i in indices]

    vertical_1 = np.linalg.norm(p2 - p6)
    vertical_2 = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)

    if horizontal < 1e-6:
        return 0.0

    return float((vertical_1 + vertical_2) / (2.0 * horizontal))


def compute_mar(landmarks: np.ndarray) -> float:
    """Compute Mouth Aspect Ratio (dense 3-pair formula).

    MAR = (Σ ||V_top - V_bot||) / (3 * ||H_left - H_right||)
    """
    h_left = landmarks[MAR_HORIZONTAL[0], :2]
    h_right = landmarks[MAR_HORIZONTAL[1], :2]
    horizontal = np.linalg.norm(h_left - h_right)

    if horizontal < 1e-6:
        return 0.0

    vertical_sum = 0.0
    for top_idx, bot_idx in MAR_VERTICAL_PAIRS:
        vertical_sum += np.linalg.norm(
            landmarks[top_idx, :2] - landmarks[bot_idx, :2]
        )

    return float(vertical_sum / (3.0 * horizontal))


def compute_iris_position(
    landmarks: np.ndarray,
    iris_center_idx: int,
    eye_outer_idx: int,
    eye_inner_idx: int,
    ring_indices: Optional[List[int]] = None,
) -> tuple:
    """Compute normalized iris position relative to eye corners using 5-point centroid averaging."""
    if ring_indices is None:
        if iris_center_idx == LEFT_IRIS_CENTER:
            ring_indices = LEFT_IRIS_RING
        elif iris_center_idx == RIGHT_IRIS_CENTER:
            ring_indices = RIGHT_IRIS_RING

    outer = np.asarray(landmarks[eye_outer_idx, :2], dtype=np.float64)
    inner = np.asarray(landmarks[eye_inner_idx, :2], dtype=np.float64)

    eye_center = (outer + inner) / 2.0
    eye_width = float(np.linalg.norm(outer - inner))

    if (
        ring_indices is not None
        and landmarks is not None
        and landmarks.shape[0] > max(ring_indices)
    ):
        ring_pts = np.asarray(landmarks[ring_indices, :2], dtype=np.float64)
        center_pt = np.asarray(landmarks[iris_center_idx, :2], dtype=np.float64)
        dists = np.linalg.norm(ring_pts - center_pt, axis=1)
        if np.all((dists > 0.2) & (dists < max(1.0, 0.6 * eye_width))):
            all_iris_indices = [iris_center_idx] + list(ring_indices)
            iris = np.mean(landmarks[all_iris_indices, :2], axis=0)
        else:
            iris = np.asarray(landmarks[iris_center_idx, :2], dtype=np.float64)
    else:
        iris = np.asarray(landmarks[iris_center_idx, :2], dtype=np.float64)

    if eye_width < 1e-6:
        return (0.0, 0.0)

    if outer[0] <= inner[0]:
        left_corner, right_corner = outer, inner
    else:
        left_corner, right_corner = inner, outer

    eye_axis = (right_corner - left_corner) / eye_width
    offset = iris - eye_center
    x = float(np.dot(offset, eye_axis) / (eye_width / 2.0))

    perp_up = np.array([eye_axis[1], -eye_axis[0]], dtype=np.float64)
    y = float(np.dot(offset, perp_up) / (eye_width / 2.0))

    if np.isnan(x) or np.isinf(x):
        x = 0.0
    if np.isnan(y) or np.isinf(y):
        y = 0.0

    return (float(np.clip(x, -1.0, 1.0)), float(np.clip(y, -1.0, 1.0)))


def compute_eye_socket_center_norm(landmarks: np.ndarray) -> Optional[np.ndarray]:
    """Compute normalized 2D midpoint of all 4 eye corners for head-translation velocity gating."""
    if landmarks is None or landmarks.ndim != 2 or len(landmarks) <= 362:
        return None
    r_w = float(np.linalg.norm(landmarks[33, :2] - landmarks[133, :2]))
    l_w = float(np.linalg.norm(landmarks[263, :2] - landmarks[362, :2]))
    mean_w = max(0.5 * (r_w + l_w), 1.0)
    center = 0.25 * (landmarks[33, :2] + landmarks[133, :2] + landmarks[263, :2] + landmarks[362, :2])
    if np.isnan(center).any() or np.isinf(center).any():
        return None
    return center / mean_w
