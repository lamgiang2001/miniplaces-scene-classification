import argparse
import csv
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

SEEDS = (42, 43, 44)
SWEEP_LRS = ("1e-4", "3e-5", "1e-5", "3e-6")

# Classes grouped by the color/lighting they share; logreg confuses within each group.
CONFUSION_GROUPS = [
    ["ski_slope", "ice_skating_rink/outdoor", "iceberg", "aquarium"],
    ["stage/indoor", "auditorium", "bar"],
    ["bamboo_forest", "rainforest", "botanical_garden", "swamp"],
    ["desert/sand", "badlands"],
]


def fmt_lr(lr):
    """0.001 -> '1e-3', 1e-05 -> '1e-5', 3e-05 -> '3e-5'."""
    mantissa, exponent = f"{lr:.0e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def load_json(path):
    with open(path) as f:
        return json.load(f)


def series(run, key, scale=1.0):
    return [scale * row[key] for row in run["history"]]


def epochs(run):
    return [row["epoch"] for row in run["history"]]


def style(ax, title, ylabel, xticks=None):
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    if xticks is not None:
        ax.set_xticks(xticks)


def save(fig, out_dir, name):
    fig.tight_layout()
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def full_class_names(predictions_csv):
    """Map class id -> full category name (e.g. 'church/outdoor') from training image paths.

    The class names stored by train.py keep only the last path component, so several
    classes show up as 'outdoor' or 'indoor'; the image folders carry the full name.
    """
    names = {}
    with open(predictions_csv) as f:
        for row in csv.DictReader(f):
            path = row["image_path"].replace("\\", "/")
            match = re.search(r"/train/[a-z]/(.+)/[^/]+$", path)
            if match:
                names[int(row["true_class_id"])] = match.group(1)
    return [names[i] for i in range(len(names))]


def read_confusion(path):
    with open(path) as f:
        rows = list(csv.reader(f))[1:]
    return np.array([[int(x) for x in row[2:]] for row in rows], dtype=float)


def short_label(name):
    return (name.replace("ice_skating_rink", "ice_rink")
                .replace("/outdoor", " (out)").replace("/indoor", "").replace("_", " "))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results", help="Folder containing the logreg run folders")
    p.add_argument("--out", default="figures", help="Where to save the PNGs")
    p.add_argument("--midterm", default=None,
                   help="Results JSON of the lr 1e-3 run (default: <results>/logreg_results.json)")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    seed_dirs = [os.path.join(args.results, f"logreg_seed{s}") for s in SEEDS]
    seeds = [load_json(os.path.join(d, "logreg_results.json")) for d in seed_dirs]
    final = seeds[0]
    mean = lambda key, scale=1.0: np.mean([series(r, key, scale) for r in seeds], axis=0)
    ep = epochs(final)
    note = f"lr = {fmt_lr(final['args']['lr'])}, mean of {len(seeds)} seeds"

    # 1. Validation accuracy per epoch
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(ep, mean("val_top1", 100), "o-", label="Validation top-1")
    ax.plot(ep, mean("val_top5", 100), "o-", label="Validation top-5")
    style(ax, "Logistic Regression: Validation Accuracy Per Epoch", "Accuracy (%)")
    ax.legend()
    fig.text(0.99, 0.01, note, ha="right", fontsize=8, color="#555555")
    save(fig, args.out, "logreg_val_accuracy.png")

    # 2. Loss per epoch
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(ep, mean("train_loss"), "o-", label="Train loss")
    ax.plot(ep, mean("val_loss"), "o-", label="Validation loss")
    style(ax, "Logistic Regression: Loss per epoch", "Cross-entropy loss")
    ax.legend()
    fig.text(0.99, 0.01, note, ha="right", fontsize=8, color="#555555")
    save(fig, args.out, "logreg_loss.png")

    # 3 and 5 need the midterm lr 1e-3 run
    midterm_path = args.midterm or os.path.join(args.results, "logreg_results.json")
    if os.path.isfile(midterm_path):
        midterm = load_json(midterm_path)
        runs = ((midterm, f"lr = {fmt_lr(midterm['args']['lr'])}"), (final, f"lr = {fmt_lr(final['args']['lr'])}"))

        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
        for run, label in runs:
            a.plot(epochs(run), series(run, "val_loss"), "o-", label=label)
            b.plot(epochs(run), series(run, "val_top1", 100), "o-", label=label)
        style(a, "Validation loss per epoch", "Validation loss", ep)
        style(b, "Validation top-1 accuracy per epoch", "Validation top-1 accuracy (%)", ep)
        a.legend()
        b.legend()
        fig.suptitle("Logistic regression: Learning Rate Comparison")
        save(fig, args.out, "logreg_lr_comparison.png")

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, (run, label), when in zip(axes, runs, ("Before", "After")):
            ax.plot(epochs(run), series(run, "train_loss"), "o-", label="Train loss")
            ax.plot(epochs(run), series(run, "val_loss"), "o-", label="Validation loss")
            style(ax, f"{when}: {label}", "Cross-entropy loss")
            ax.legend()
        fig.suptitle("Logistic regression: Loss per epoch before and after the learning-rate fix")
        save(fig, args.out, "logreg_before_after.png")
    else:
        print(f"Skipping lr comparison and before/after plots: {midterm_path} not found")

    # 4. Learning-rate sweep
    sweep = {}
    for lr in SWEEP_LRS:
        path = os.path.join(args.results, "sweep", f"lr{lr}", "logreg_results.json")
        if os.path.isfile(path):
            sweep[lr] = load_json(path)
    if sweep:
        any_run = next(iter(sweep.values()))
        k = lambda n: f"{n // 1000}k" if n and n % 1000 == 0 else str(n)
        subset = (f"{k(any_run['args'].get('train_subset'))} training / "
                  f"{k(any_run['args'].get('val_subset'))} validation images")
        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
        for lr, run in sweep.items():
            a.plot(epochs(run), series(run, "val_loss"), "o-", label=f"lr = {lr}")
            b.plot(epochs(run), series(run, "val_top1", 100), "o-", label=f"lr = {lr}")
        style(a, "Validation loss per epoch", "Validation loss", epochs(any_run))
        style(b, "Validation top-1 accuracy per epoch", "Validation top-1 accuracy (%)", epochs(any_run))
        a.legend()
        b.legend()
        fig.suptitle(f"Logistic regression: Learning Rate Sweep ({subset})")
        save(fig, args.out, "logreg_lr_sweep.png")
    else:
        print("Skipping lr sweep plot: no results/sweep/lr*/ folders found")

    # 6. Confusion clusters on the test set, averaged over seeds
    names = full_class_names(os.path.join(seed_dirs[0], "logreg_validation_predictions.csv"))
    confusion = np.mean(
        [read_confusion(os.path.join(d, "logreg_test_confusion_matrix.csv")) for d in seed_dirs], axis=0)
    confusion = 100 * confusion / confusion.sum(axis=1, keepdims=True)  # % of each true class
    selected = [n for group in CONFUSION_GROUPS for n in group]
    idx = [names.index(n) for n in selected]
    sub = confusion[np.ix_(idx, idx)]
    labels = [short_label(n) for n in selected]

    cmap = LinearSegmentedColormap.from_list(
        "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    with plt.rc_context({"font.size": 7}):
        fig, ax = plt.subplots(figsize=(3.5, 3.35))
        im = ax.imshow(sub, cmap=cmap, vmin=0, vmax=50)
        for i in range(len(selected)):
            for j in range(len(selected)):
                if sub[i, j] >= 5:
                    ax.text(j, i, f"{sub[i, j]:.0f}", ha="center", va="center", fontsize=6,
                            color="white" if sub[i, j] >= 25 else "#1f1f1f")
        ax.set_xticks(range(len(selected)), labels, rotation=60, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(selected)), labels)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        for edge in np.cumsum([len(g) for g in CONFUSION_GROUPS])[:-1] - 0.5:
            ax.axhline(edge, color="#6b6b6b", lw=0.6)
            ax.axvline(edge, color="#6b6b6b", lw=0.6)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label("% of true class", fontsize=6)
        cbar.ax.tick_params(labelsize=6, length=0)
        cbar.outline.set_visible(False)
        fig.tight_layout()
        path = os.path.join(args.out, "logreg_confusion_clusters.png")
        fig.savefig(path, dpi=300)
        plt.close(fig)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()