# miniplaces-scene-classification

## Dataset setup

The MiniPlaces dataset is not included in this repository, so cloning this
project does not download the images or labels. Find the dataset and its
download instructions in the [CSAILVision MiniPlaces repository](https://github.com/CSAILVision/miniplaces),
then download and extract it separately. The dataset is large and is kept out
of GitHub.

The trainer needs a label root containing `data/train.txt`, `data/val.txt`,
and `data/categories.txt`, and an image root containing the image paths listed
in those label files. These can be separate folders. For example:

```text
/path/to/miniplaces-labels/
└── data/
    ├── train.txt
    ├── val.txt
    └── categories.txt

/path/to/miniplaces-images/
├── train/
└── val/
```

Pass the extracted locations with `--data_root` and `--image_root` (replace
the example paths with your own):

```bash
python train.py \
  --data_root "/path/to/miniplaces-labels" \
  --image_root "/path/to/miniplaces-images" \
  --model cnn
```

## Train and evaluate the CNN

Install the Python dependencies in your active environment:

```bash
python -m pip install -r requirements.txt
```

Run a five-epoch CNN experiment:

```bash
python train.py --data_root "data 2" --image_root data/images --model cnn \
  --epochs 5 --batch_size 128 --train_subset 5000 --val_subset 2000 \
  --skip_test --num_workers 2 --out_dir results
```

The command reads labels from `data 2/data/train.txt`, uses a class-balanced
5,000-image subset for training, and measures top-1/top-5 accuracy on a separate
2,000-image validation subset drawn from the remaining training examples. The
official validation split is skipped for this experiment.

The shared trainer writes the epoch metrics table to `results/cnn_metrics.csv`,
the loss and accuracy plots to `results/cnn_metrics.svg`, the confusion-matrix
table and heatmap to `results/cnn_confusion_matrix.csv` and
`results/cnn_confusion_matrix.svg`, and the checkpoint and full metrics JSON
under `results/`. It also writes `results/cnn_validation_predictions.csv` with
the true class, predicted class, correct/incorrect flag, and confidence for each
evaluated validation image. The shared data loader applies the same image
preprocessing for training and evaluation.

## Compare learning-rate runs

After training the same model at two learning rates, compare their per-epoch
validation curves with the standard-library-only plotting script:

```bash
python plot_lr_comparison.py \
  results/cnn_full/cnn_metrics.csv \
  results/cnn_lr_1e-4/cnn_metrics.csv \
  --labels "lr = 1e-3" "lr = 1e-4" \
  --output-dir results/cnn_lr_comparison
```

Each input CSV must contain `epoch`, `val_loss`, `val_top1`, `val_top5`, and
`val_macro_f1` columns with matching epoch numbers. The script writes separate
validation-loss, top-1 accuracy, top-5 accuracy, and macro-F1 SVGs to the
output directory. Accuracy and macro-F1 values are converted from fractions to
percentages for the charts. No plotting packages need to be installed.