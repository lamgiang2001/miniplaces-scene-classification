# MiniPlaces Scene Classification

COSC 50523 Deep Learning Semester Project  
Texas Christian University  
Axis Raiders: Giang Tran, An Cao, and Anneliise Larson

## Project Overview

The goal of this project is to classify images from the MiniPlaces dataset into 100 scene categories. We compare three model architectures: logistic regression (baseline), multilayer perceptron (MLP), and convolutional neural network (CNN).

The main question we are investigating is whether a CNN's built-in assumption that nearby pixels are related improves scene classification compared to models that treat images as flat vectors.

## Dataset and Preprocessing

We use MiniPlaces, a subset of the Places2 dataset, available at:
https://github.com/CSAILVision/miniplaces

The MiniPlaces dataset contains 120,000 images of size 128 × 128 across 100 scene categories. The official dataset consists of 100,000 training images, 10,000 validation images, and 10,000 testing images.

However, the official test labels are not publicly available. Therefore, we use the official validation set as our held-out test set and create a stratified validation split from the original training set.

| Split      | Images | Source                       |
|------------|-------:|------------------------------|
| Train      | 90,000 | 90% of official train        |
| Validation | 10,000 | 10% of official train        |
| Test       | 10,000 | official validation set      |

Preprocessing: Images are converted to RGB, resized to 128 × 128, scaled to [0,1], and normalized using ImageNet mean and standard deviation. Random horizontal flipping (p=0.5) is applied during training only.


## Setup

```bash
pip install -r requirements.txt
```

Download and extract the MiniPlaces dataset. `--data_root` should point to the folder containing `data/train.txt`, `data/val.txt`, and `data/categories.txt`. Checkpoints and data are not included in this repository.  

### Dataset folder layout 

The label root and image root can be separate folders:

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

Pass them with `--data_root` and `--image_root`.

## Training

All models are trained from scratch using cross-entropy loss, the AdamW optimizer, a weight decay of 1e-4, a batch size of 128, and 15 epochs. Test results use the checkpoint with the best validation top-1.

Example training command:

```bash
python train.py --data_root /path/to/miniplaces --model mlp_baseline --epochs 15 --lr 1e-4 --seed 42 --out_dir results/lr1e-4
```

Change the `--model` and `--lr` arguments to train different models:

- Logistic regression: `--model logreg --lr 1e-5`
- MLP: `--model mlp_baseline --lr 1e-4`
- CNN: `--model cnn --lr 1e-4`

Use `--seed` to specify the random seed and `--image_root` if images are stored separately from the label files.

Results (metrics, predictions, and confusion matrices) are saved to `--out_dir` (default `results/`). Use separate output directories for different runs.

To evaluate a saved checkpoint without retraining, add `--eval_only` and specify the corresponding output directory.

## Compare learning-rate runs

After training the **same model** at two learning rates, compare their per-epoch
validation curves with the standard-library-only plotting script. It works for any
of the three models (logistic regression, MLP, or CNN). You choose the two rates
and label them yourself.

```bash
python plot_lr_comparison.py <same arguments as before>
# replace the two metrics CSV paths and the two labels with your own runs
```

Example inputs for the MLP: `results/lr1e-3/mlp_baseline_metrics.csv` and
`results/lr1e-4/mlp_baseline_metrics.csv`.

**Input requirements**
- Each CSV needs `epoch`, `val_loss`, `val_top1`, `val_top5`, and `val_macro_f1` columns.
- Both runs must have matching epoch numbers.
- The two runs should differ only in learning rate (same model, seed, data split,
  and epochs) so the comparison is fair.

**Output:** four SVGs in the output directory (validation loss, top-1, top-5, and
macro-F1). Accuracy and macro-F1 are converted from fractions to percentages. No
plotting packages are needed.


## Models

- **Logistic Regression:** Flattens the image and uses a single linear layer with no hidden layers or activation.
- **MLP:** Flattens the image, followed by one 512-unit hidden layer with ReLU activation, dropout (p=0.5), and a 100-unit output layer.
- **CNN:** Uses four convolutional blocks with batch normalization, ReLU, and max pooling, followed by adaptive average pooling, a 128-unit fully connected layer with ReLU activation, dropout (p=0.3), and a 100-unit output layer.

## Results

| Model | Parameters | Test Top-1 (%) | Test Top-5 (%) | Macro F1 (%) |
|---|---:|---:|---:|---:|
| Logistic Regression | 4.9M | 9.75 ± 0.20 | 26.07 ± 0.21 | 7.95 ± 0.12 |
| MLP | 25.2M | 11.9 | 32.1 | 10.3 |
| CNN | 0.93M | 31.6 | 63.0 | 29.6 |

Logistic regression results are reported as mean ± standard deviation across three seeds (42, 43, and 44). MLP and CNN results use seed 42.

The CNN achieved the highest classification accuracy despite having the fewest parameters.

## Files

- `train.py`: shared training and evaluation script
- `data_pipeline.py`: data loading and preprocessing
- `models/`: model definitions
- `src/`: CNN model code and helper scripts
- `plot_logreg.py`: logistic regression figures
- `plot_results.py`: MLP figures
- `plot_lr_comparison.py`: CNN learning-rate comparison
- `inspect_cases.py`: qualitative error analysis
- `tests/`: unit tests
- `results/`: saved training results
- `figures/`: generated figures
- `requirements.txt`: project dependencies
