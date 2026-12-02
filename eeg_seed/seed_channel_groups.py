"""SEED 62-channel montage: 5 exclusive brain regions + optional hemisphere."""

import numpy as np

# Standard SEED channel order (62 channels)
SEED_CHANNEL_NAMES = [
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8",
    "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8",
    "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8",
    "PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8",
    "CB1", "O1", "OZ", "O2", "CB2",
]

REGION_NAMES = ["frontal", "temporal", "central", "parietal", "occipital"]
NUM_REGIONS = len(REGION_NAMES)


def _build_channel_to_region() -> np.ndarray:
    mapping = np.zeros(62, dtype=np.int64)
    for i, name in enumerate(SEED_CHANNEL_NAMES):
        n = name.upper()
        if n.startswith(("FP", "AF", "F")):
            mapping[i] = 0  # frontal
        elif n.startswith(("T", "FT", "TP")) and not n.startswith(("TP7", "TP8")):
            if n in ("T7", "T8", "FT7", "FT8", "TP7", "TP8"):
                mapping[i] = 1  # temporal
            elif n.startswith("T"):
                mapping[i] = 1
            elif n.startswith(("FT", "TP")):
                mapping[i] = 1
            else:
                mapping[i] = 1
        elif n.startswith(("T7", "T8")):
            mapping[i] = 1
        elif n.startswith(("FT7", "FT8", "TP7", "TP8")):
            mapping[i] = 1
        elif n.startswith(("C", "FC", "CP")) and not n.startswith("CB"):
            mapping[i] = 2  # central
        elif n.startswith("P") and not n.startswith("PO"):
            mapping[i] = 3  # parietal
        elif n.startswith(("O", "PO", "CB", "OZ")):
            mapping[i] = 4  # occipital
        else:
            mapping[i] = 2  # default central
    # Fix explicit assignments for clarity
    for i, name in enumerate(SEED_CHANNEL_NAMES):
        n = name.upper()
        if n.startswith(("FP", "AF")) or (n.startswith("F") and not n.startswith("FC")):
            mapping[i] = 0
        elif n in ("T7", "T8", "FT7", "FT8", "TP7", "TP8"):
            mapping[i] = 1
        elif n.startswith(("C", "FC", "CP")) and not n.startswith("CB"):
            mapping[i] = 2
        elif n.startswith("P") and not n.startswith("PO"):
            mapping[i] = 3
        elif n.startswith(("O", "PO", "CB", "OZ")):
            mapping[i] = 4
    return mapping


def _build_channel_to_hemisphere() -> np.ndarray:
    """Return [62, 2] one-hot: [is_left, is_right]. Midline channels get 0.5/0.5."""
    hemi = np.zeros((62, 2), dtype=np.float32)
    for i, name in enumerate(SEED_CHANNEL_NAMES):
        n = name.upper()
        if n.endswith("Z") or n.endswith("Z"):
            hemi[i, 0] = 0.5
            hemi[i, 1] = 0.5
        elif any(n.endswith(s) for s in ("1", "3", "5", "7")) or n in ("FP1", "CB1"):
            hemi[i, 0] = 1.0
        else:
            hemi[i, 1] = 1.0
    return hemi


CHANNEL_TO_REGION = _build_channel_to_region()
CHANNEL_TO_HEMISPHERE = _build_channel_to_hemisphere()

# Flattened 310 = 62 * 5 bands; channel index for flat idx i: i // 5
FLAT_TO_CHANNEL = np.repeat(np.arange(62), 5)


def flat_idx_to_channel(flat_idx: int) -> int:
    return flat_idx // 5


def flat_idx_to_band(flat_idx: int) -> int:
    return flat_idx % 5
