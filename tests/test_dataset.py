"""Tests for numerical frame sorting, gap-aware sequence slicing, and scaling."""

import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from drowsiness.dataset import (
    apply_standard_scaler,
    create_contiguous_sequences,
    fit_standard_scaler,
    group_images,
    grouped_partitions,
    parse_frame_filename,
)


class TestDataset(unittest.TestCase):
    def test_parse_frame_filename(self):
        self.assertEqual(
            parse_frame_filename("001_glasses_nonsleepyCombination_42_notdrowsy.jpg"),
            ("001_glasses_nonsleepyCombination", 42),
        )
        self.assertIsNone(parse_frame_filename(".DS_Store"))
        self.assertIsNone(parse_frame_filename("bad_name.jpg"))

    def test_numerical_sorting_and_contiguous_sequences(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            # Create frames 0..34 and 100..129 (gap of 66 frames) plus .DS_Store
            indices = list(range(0, 35)) + list(range(100, 130))
            for idx in indices:
                (folder / f"001_glasses_test_{idx}_drowsy.jpg").touch()
            (folder / ".DS_Store").touch()

            groups = group_images(folder)
            self.assertEqual(list(groups.keys()), ["001_glasses_test"])
            frame_nums = [item[0] for item in groups["001_glasses_test"]]
            # Verify strict numerical order (2 comes before 10, 100 comes after 34)
            self.assertEqual(frame_nums, sorted(indices))

            seqs, labels, sess = create_contiguous_sequences(
                groups, label=1, seq_length=30, step=30, max_gap=1
            )
            # Expect 1 sequence from 0..29 and 1 sequence from 100..129 (30..34 dropped, no gap jump!)
            self.assertEqual(len(seqs), 2)
            self.assertEqual(labels, [1, 1])
            self.assertEqual(sess, ["001_glasses_test", "001_glasses_test"])
            self.assertEqual(
                [parse_frame_filename(p.name)[1] for p in seqs[0]],
                list(range(0, 30)),
            )
            self.assertEqual(
                [parse_frame_filename(p.name)[1] for p in seqs[1]],
                list(range(100, 130)),
            )

    def test_disjoint_training_validation_and_test_people(self):
        people = np.repeat(["a", "b", "c", "d"], [3, 5, 6, 2])
        splits = grouped_partitions(people)
        self.assertEqual(sorted(np.concatenate(splits)), list(range(len(people))))
        self.assertEqual(sum(len(set(people[i])) for i in splits), 4)
        with self.assertRaises(ValueError):
            grouped_partitions(["a", "b"])

    def test_standard_scaler_zero_variance_guard(self):
        X = np.ones((5, 10, 4), dtype=np.float32)
        X[:, :, 0] = np.arange(50, dtype=np.float32).reshape(5, 10)
        mean, std = fit_standard_scaler(X)
        self.assertEqual(std[1], 1.0)
        X_norm = apply_standard_scaler(X, mean, std)
        self.assertFalse(np.isnan(X_norm).any())
        self.assertAlmostEqual(float(X_norm[:, :, 0].mean()), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
