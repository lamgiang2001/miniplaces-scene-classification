import unittest

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from data_pipeline import ImageTransform


class _SingleImageDataset(Dataset):
    def __init__(self):
        self.transform = ImageTransform(augment=False)

    def __len__(self):
        return 1

    def __getitem__(self, index):
        image = Image.new("RGB", (4, 4), color=(128, 64, 32))
        return self.transform(image), index


class ImageTransformWorkerTests(unittest.TestCase):
    def test_transform_applies_rgb_normalization(self):
        image = Image.new("RGB", (4, 4), color=(255, 64, 32))

        transformed = ImageTransform(augment=False)(image)

        expected_pixel = torch.tensor(
            [
                (1.0 - 0.485) / 0.229,
                (64 / 255.0 - 0.456) / 0.224,
                (32 / 255.0 - 0.406) / 0.225,
            ]
        )
        expected = expected_pixel[:, None, None].expand(3, 128, 128)
        torch.testing.assert_close(transformed, expected)

    def test_transform_works_in_a_dataloader_worker(self):
        loader = DataLoader(_SingleImageDataset(), batch_size=1, num_workers=2)

        images, labels = next(iter(loader))

        self.assertEqual(tuple(images.shape), (1, 3, 128, 128))
        self.assertEqual(labels.tolist(), [0])
        self.assertTrue(torch.isfinite(images).all())


if __name__ == "__main__":
    unittest.main()
