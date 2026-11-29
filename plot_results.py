"""
Plot MLP training results (15 epochs)

Makes 4 different figures:
  1. Validation accuracy (top-1 and top-5) per epoch
  2. Loss (training and validation) per epoch
  3. Learning rate comparison: Validation loss and validation top-1 accuracy per epoch, comparing 0.001 and 0.0001 learning rates
  4. Best and worst 5 classes on the test set (top-1 accuracy per class)

"""

import csv
import json
import os
import matplotlib.pyplot as plt

with open("results/lr1e-4/mlp_baseline_results.json") as f:
    results = json.load(f)
history = results["history"]

epochs = [row["epoch"] for row in history]
os.makedirs("figures", exist_ok=True)

# Plot 1:  Validation accuracy (top-1 and top-5) per epoch
plt.figure(figsize=(6, 4))
plt.plot(epochs, [100 * row["val_top1"] for row in history], marker="o", label="Validation top-1")
plt.plot(epochs, [100 * row["val_top5"] for row in history], marker="o", label="Validation top-5")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("MLP Baseline: Validation Accuracy Per Epoch")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("figures/mlp_val_accuracy.png", dpi=200)
plt.close()

# Plot 2: Loss (training and validation) per epoch
plt.figure(figsize=(6, 4))
plt.plot(epochs, [row["train_loss"] for row in history], marker="o", label="Train loss")
plt.plot(epochs, [row["val_loss"] for row in history], marker="o", label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Cross-entropy loss")
plt.title("MLP Baseline: Loss per epoch")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("figures/mlp_loss.png", dpi=200)
plt.close()

# Plot 3: Learning rate comparison: Validation loss and validation top-1 accuracy per epoch, comparing 0.001 and 0.0001 learning rates
runs = {
    "lr = 1e-3": "results/lr1e-3/mlp_baseline_results.json",
    "lr = 1e-4": "results/lr1e-4/mlp_baseline_results.json",
}
fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))
for label, path in runs.items():
    with open(path) as f:
        run_history = json.load(f)["history"]
    run_epochs = [row["epoch"] for row in run_history]
    ax_loss.plot(run_epochs, [row["val_loss"] for row in run_history], marker="o", label=label)
    ax_acc.plot(run_epochs, [100 * row["val_top1"] for row in run_history], marker="o", label=label)
for ax, ylabel, title in ((ax_loss, "Validation loss", "Validation loss per epoch"),
                          (ax_acc, "Validation top-1 accuracy (%)", "Validation top-1 accuracy per epoch")):
    ax.set_xticks(run_epochs)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
fig.suptitle("MLP baseline: Learning Rate Comparison")
fig.tight_layout()
fig.savefig("figures/lr_comparison.png", dpi=200)
plt.close(fig)

# Plot 4: Best and worst 5 classes on the test set
# Per-class accuracy comes from the file train.py saved for the trained model (no retraining).
with open("results/lr1e-4/mlp_baseline_test_per_class.csv") as f:
    per_class = list(csv.DictReader(f))

# Full class names (e.g. "swimming_pool/outdoor"), since several classes end in "outdoor"
data_root = results["args"]["data_root"]
full_names = {}
with open(os.path.join(data_root, "data", "categories.txt")) as f:
    for line in f:
        path, idx = line.strip().rsplit(" ", 1)
        full_names[int(idx)] = path.lstrip("/").split("/", 1)[-1]

# Sort by accuracy (recall = fraction of that class's test images predicted correctly)
ranked = sorted(per_class, key=lambda row: float(row["recall"]), reverse=True)
best, worst = ranked[:5], ranked[-5:]
shown = best + worst
names = [full_names[int(row["class_id"])] for row in shown]
accuracy = [100 * float(row["recall"]) for row in shown]
colors = ["tab:blue"] * 5 + ["tab:orange"] * 5

plt.figure(figsize=(7, 4.5))
plt.barh(names[::-1], accuracy[::-1], color=colors[::-1])  # reversed so the best class is on top
for i, value in enumerate(accuracy[::-1]):
    plt.text(value + 0.5, i, f"{value:.0f}%", va="center")
plt.xlabel("Test top-1 accuracy (%)")
plt.title("MLP Baseline: Best and Worst 5 Classes")
plt.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="tab:blue"),
                    plt.Rectangle((0, 0), 1, 1, color="tab:orange")],
           labels=["Best 5", "Worst 5"], loc="center right")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("figures/mlp_best_worst_classes.png", dpi=200)
plt.close()
