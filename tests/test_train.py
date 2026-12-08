import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from train import write_prediction_csv


class _OneSampleDataset(Dataset):
    pairs = [("sample.jpg", 0)]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        return torch.zeros(3, 4, 4), self.pairs[index][1]


class _FixedModel(torch.nn.Module):
    def forward(self, images):
        logits = torch.tensor([2.0, 1.0], device=images.device)
        return logits.expand(images.shape[0], -1)


class PredictionReportTests(unittest.TestCase):
    def test_writes_predictions_and_metrics_for_named_artifact(self):
        class_names = ["first", "second"]

        with tempfile.TemporaryDirectory() as output_dir:
            predictions_path = Path(output_dir) / "validation_predictions.csv"

            write_prediction_csv(
                _FixedModel(),
                DataLoader(_OneSampleDataset(), batch_size=1),
                "cpu",
                output_dir,
                class_names,
                str(predictions_path),
                "validation",
            )

            self.assertTrue(predictions_path.is_file())
            self.assertTrue(
                (Path(output_dir) / "validation_confusion_matrix.csv").is_file()
            )
            self.assertTrue(
                (Path(output_dir) / "validation_per_class.csv").is_file()
            )


if __name__ == "__main__":
    unittest.main()
