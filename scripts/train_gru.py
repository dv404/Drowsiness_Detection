"""Reproducible GRU training and evaluation pipeline for NTHU-DDD sequences."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from tensorflow.keras.utils import set_random_seed
from tensorflow.keras.callbacks import EarlyStopping

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drowsiness.config import (  # noqa: E402
    DATA_DIR,
    GRU_MODEL_PATH,
    HAAR_CASCADE_PATH,
    LANDMARK_PREDICTOR_PATH,
    SCALER_STATS_PATH,
    SEQ_LENGTH,
)
from drowsiness.dataset import (  # noqa: E402
    apply_standard_scaler,
    fit_standard_scaler,
    grouped_partitions,
    load_nthuddd_sequences,
    subject_ids_from_sessions,
)
from drowsiness.features import LandmarkFeatureExtractor, add_temporal_deltas  # noqa: E402
from drowsiness.model import build_gru_model, hybrid_predict_3level, save_artifacts  # noqa: E402

_WORKER_EXTRACTOR: LandmarkFeatureExtractor | None = None


def _init_worker(detector: str) -> None:
    global _WORKER_EXTRACTOR
    _WORKER_EXTRACTOR = LandmarkFeatureExtractor(
        predictor_path=LANDMARK_PREDICTOR_PATH,
        detector_backend=detector,
        cascade_path=HAAR_CASCADE_PATH,
    )


def _process_sequence_worker(
    item: tuple[list[Path], int, str],
) -> tuple[list[list[float]], int, str] | None:
    assert _WORKER_EXTRACTOR is not None
    seq_paths, label, sess = item
    feat_seq = []
    for img_path in seq_paths:
        feats = _WORKER_EXTRACTOR.extract_ear_mar_from_image(img_path)
        if feats is None:
            return None
        feat_seq.append(feats)
    return feat_seq, label, sess


def extract_or_load_features(
    data_dir: Path,
    cache_path: Path,
    seq_length: int,
    step: int,
    max_sequences: int | None,
    detector: str,
    workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `[ear, mar]` sequences with dlib or load them from `.npz` cache."""
    if cache_path.exists():
        print(f"-> Loading cached sequence features from {cache_path}")
        cached = np.load(cache_path, allow_pickle=False)
        return cached["X"], cached["y"], cached["groups"]

    seqs, labels, session_keys = load_nthuddd_sequences(
        data_dir, seq_length=seq_length, step=step, max_gap=1
    )
    print(f"-> Found {len(seqs)} contiguous sequences of length {seq_length}.")
    if max_sequences is not None and max_sequences < len(seqs):
        rng = np.random.default_rng(42)
        indices = rng.choice(len(seqs), size=max_sequences, replace=False)
        seqs = [seqs[i] for i in indices]
        labels = [labels[i] for i in indices]
        session_keys = [session_keys[i] for i in indices]
        print(f"-> Subsampled to {len(seqs)} sequences.")

    items = list(zip(seqs, labels, session_keys))
    X_list, y_list, g_list = [], [], []
    skipped = 0

    if workers > 1:
        print(f"-> Extracting landmarks with {workers} parallel workers ({detector})...")
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(detector,)
        ) as pool:
            for idx, res in enumerate(pool.map(_process_sequence_worker, items, chunksize=8), 1):
                if res is None:
                    skipped += 1
                else:
                    feat_seq, label, sess = res
                    X_list.append(feat_seq)
                    y_list.append(label)
                    g_list.append(sess)
                if idx % 200 == 0 or idx == len(items):
                    print(f"   Processed {idx}/{len(items)} sequences (valid={len(X_list)}, skipped={skipped})")
    else:
        _init_worker(detector)
        for idx, item in enumerate(items, 1):
            res = _process_sequence_worker(item)
            if res is None:
                skipped += 1
            else:
                feat_seq, label, sess = res
                X_list.append(feat_seq)
                y_list.append(label)
                g_list.append(sess)
            if idx % 200 == 0 or idx == len(items):
                print(f"   Processed {idx}/{len(items)} sequences (valid={len(X_list)}, skipped={skipped})")

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int32)
    groups = np.asarray(g_list)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, X=X, y=y, groups=groups)
    print(f"-> Saved extracted features to {cache_path}")
    return X, y, groups


def main() -> int:
    default_workers = max(1, min(6, (os.cpu_count() or 2) - 1))
    parser = argparse.ArgumentParser(description="Train and evaluate GRU drowsiness model")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--cache",
        type=Path,
        default=ROOT / "data" / "processed" / "nthuddd_features.npz",
    )
    parser.add_argument("--seq-length", type=int, default=SEQ_LENGTH)
    parser.add_argument("--step", type=int, default=30)
    parser.add_argument("--max-sequences", type=int, default=None)
    parser.add_argument("--detector", choices=["hog", "haar"], default="hog")
    parser.add_argument("--workers", type=int, default=default_workers)
    parser.add_argument(
        "--split-by",
        choices=["session", "subject"],
        default="subject",
        help="Group split granularity to prevent temporal leakage",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    X_raw, y, session_groups = extract_or_load_features(
        args.data_dir,
        args.cache,
        args.seq_length,
        args.step,
        args.max_sequences,
        args.detector,
        args.workers,
    )
    if len(X_raw) == 0:
        print("Error: no valid sequences extracted.")
        return 1

    split_groups = (
        np.asarray(subject_ids_from_sessions(session_groups))
        if args.split_by == "subject"
        else session_groups
    )

    set_random_seed(42)
    train_idx, val_idx, test_idx = grouped_partitions(split_groups)
    print(f"Train={len(train_idx)}, validation={len(val_idx)}, test={len(test_idx)}")
    if len(np.unique(y[train_idx])) < 2:
        raise ValueError("Training split contains only one class. Add more groups.")

    X_train_raw, X_test_raw = X_raw[train_idx], X_raw[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    X_train_4f = add_temporal_deltas(X_train_raw)
    X_test_4f = add_temporal_deltas(X_test_raw)

    # Fit normalization strictly on training data to avoid data leakage
    mean, std = fit_standard_scaler(X_train_4f)
    X_train_norm = apply_standard_scaler(X_train_4f, mean, std)
    X_val_norm = apply_standard_scaler(add_temporal_deltas(X_raw[val_idx]), mean, std)
    X_test_norm = apply_standard_scaler(X_test_4f, mean, std)

    model = build_gru_model(seq_length=args.seq_length, num_features=4)
    early_stop = EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
    model.fit(
        X_train_norm,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(X_val_norm, y[val_idx]),
        callbacks=[early_stop],
        verbose=1,
    )

    probs = model.predict(X_test_norm, verbose=0).flatten()
    preds = (probs > 0.5).astype(int)
    print(f"\n=== GRU Binary Evaluation (split_by={args.split_by}, n_train={len(y_train)}, n_test={len(y_test)}) ===")
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    if len(np.unique(y_test)) == 2:
        print(f"ROC-AUC:  {roc_auc_score(y_test, probs):.4f}")
    print(classification_report(y_test, preds, labels=[0, 1], zero_division=0, target_names=["Alert (0)", "Drowsy (1)"]))
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

    # Evaluate hybrid 3-level predictions on raw test sequences
    hybrid_levels = np.array(
        [hybrid_predict_3level(model, seq_raw, mean, std)[0] for seq_raw in X_test_raw]
    )
    counts = {k: int(np.sum(hybrid_levels == k)) for k in (0, 1, 2)}
    print("\n=== Hybrid 3-Level Distribution on Test Set ===")
    print("Counts (0=Alert, 1=Warning, 2=Drowsy):", counts)

    hybrid_warn_or_drowsy = (hybrid_levels >= 1).astype(int)
    print(f"Hybrid (Warning+Drowsy vs Alert) Accuracy: {accuracy_score(y_test, hybrid_warn_or_drowsy):.4f}")
    print(classification_report(y_test, hybrid_warn_or_drowsy, labels=[0, 1], zero_division=0, target_names=["Alert (0)", "Warning/Drowsy (>=1)"]))

    save_artifacts(model, mean, std, GRU_MODEL_PATH, SCALER_STATS_PATH)
    print(f"-> Saved model to {GRU_MODEL_PATH} and scaler to {SCALER_STATS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
