"""Dataset parsing, numerical frame sorting, gap-aware sequencing, and scaling."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def parse_frame_filename(filename: str) -> Optional[Tuple[str, int]]:
    """Parse NTHU-DDD style filename `<subject>_<glasses>_<behavior>_<frame>_<label>.jpg`.

    Returns `(group_key, frame_index)` or `None` if the filename does not match.
    """
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) < 5:
        return None
    try:
        frame_idx = int(parts[3])
    except ValueError:
        return None
    group_key = f"{parts[0]}_{parts[1]}_{parts[2]}"
    return group_key, frame_idx


def group_images(folder_path: Path | str) -> Dict[str, List[Tuple[int, Path]]]:
    """Group `.jpg` images by recording session and sort numerically by frame index."""
    folder = Path(folder_path)
    groups: Dict[str, List[Tuple[int, Path]]] = defaultdict(list)

    for path in folder.iterdir():
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        parsed = parse_frame_filename(path.name)
        if parsed is None:
            continue
        group_key, frame_idx = parsed
        groups[group_key].append((frame_idx, path))

    for key in groups:
        groups[key].sort(key=lambda item: item[0])

    return dict(groups)


def create_contiguous_sequences(
    groups: Dict[str, List[Tuple[int, Path]]],
    label: int,
    seq_length: int = 30,
    step: int = 30,
    max_gap: int = 1,
) -> Tuple[List[List[Path]], List[int], List[str]]:
    """Build fixed-length sequences without crossing temporal frame gaps.

    When frame numbers jump by more than `max_gap` (e.g., frames removed for the
    opposite label), the contiguous run is split before slicing windows.
    """
    sequences: List[List[Path]] = []
    labels: List[int] = []
    session_keys: List[str] = []

    for key in sorted(groups.keys()):
        items = groups[key]
        if len(items) < seq_length:
            continue

        # Partition into contiguous runs where consecutive frame_idx diff <= max_gap
        runs: List[List[Path]] = [[items[0][1]]]
        prev_idx = items[0][0]
        for frame_idx, path in items[1:]:
            if frame_idx - prev_idx <= max_gap:
                runs[-1].append(path)
            else:
                runs.append([path])
            prev_idx = frame_idx

        for run in runs:
            if len(run) < seq_length:
                continue
            for start in range(0, len(run) - seq_length + 1, step):
                sequences.append(run[start : start + seq_length])
                labels.append(label)
                session_keys.append(key)

    return sequences, labels, session_keys


def load_nthuddd_sequences(
    data_dir: Path | str,
    seq_length: int = 30,
    step: int = 30,
    max_gap: int = 1,
) -> Tuple[List[List[Path]], List[int], List[str]]:
    """Load drowsy (label=1) and notdrowsy (label=0) sequences from `Multi class/train`."""
    root = Path(data_dir)
    drowsy_dir = root / "drowsy"
    non_drowsy_dir = root / "notdrowsy"

    if not drowsy_dir.is_dir() or not non_drowsy_dir.is_dir():
        raise FileNotFoundError(
            f"Expected 'drowsy/' and 'notdrowsy/' directories inside {root}"
        )

    all_sequences: List[List[Path]] = []
    all_labels: List[int] = []
    all_groups: List[str] = []

    for subfolder in sorted(drowsy_dir.iterdir()):
        if not subfolder.is_dir():
            continue
        groups = group_images(subfolder)
        seqs, labs, sess = create_contiguous_sequences(
            groups, label=1, seq_length=seq_length, step=step, max_gap=max_gap
        )
        all_sequences.extend(seqs)
        all_labels.extend(labs)
        all_groups.extend(sess)

    non_groups = group_images(non_drowsy_dir)
    seqs, labs, sess = create_contiguous_sequences(
        non_groups, label=0, seq_length=seq_length, step=step, max_gap=max_gap
    )
    all_sequences.extend(seqs)
    all_labels.extend(labs)
    all_groups.extend(sess)

    return all_sequences, all_labels, all_groups


def subject_ids_from_sessions(session_keys: Sequence[str]) -> List[str]:
    """Extract subject identifier (e.g. '001') from session keys ('001_glasses_...')."""
    return [key.split("_")[0] for key in session_keys]


def fit_standard_scaler(X_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute feature-wise mean and standard deviation on training sequences only."""
    flat = X_train.reshape(-1, X_train.shape[-1])
    mean = flat.mean(axis=0).astype(np.float32)
    std = flat.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def apply_standard_scaler(
    X: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Standardize `(N, T, F)` or `(T, F)` sequences using fitted mean and std."""
    safe_std = np.where(std < 1e-6, 1.0, std)
    return ((X - mean) / safe_std).astype(np.float32)


def grouped_partitions(groups: Sequence[str], seed: int = 42):
    """Reserve independent groups for early stopping and final scoring."""
    from sklearn.model_selection import GroupShuffleSplit

    keys = np.asarray(groups)
    if len(np.unique(keys)) < 3:
        raise ValueError("Need at least three distinct groups for train, validation and test")
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    dev, test = next(outer.split(keys, groups=keys))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 1)
    train, val = next(inner.split(keys[dev], groups=keys[dev]))
    return dev[train], dev[val], test
