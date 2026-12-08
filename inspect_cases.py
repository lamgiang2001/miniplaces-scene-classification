## Inspect individual test cases from a trained model's saved predictions.

import argparse
import csv
import os
import re
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

DEFAULT_PREDICTIONS = os.path.join("results", "logreg_seed42", "logreg_test_predictions.csv")


def read_full_class_names(data_root):
    """Map class id -> full category name from categories.txt (e.g. 'church/outdoor')."""
    path = os.path.join(data_root, "data", "categories.txt")
    if not os.path.isfile(path):
        return None
    names = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                # '/c/church/outdoor 12' -> 'church/outdoor'
                names[int(parts[1])] = "/".join(parts[0].strip("/").split("/")[1:])
    return names


def read_predictions(path, full_names):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            true_id, pred_id = int(r["true_class_id"]), int(r["predicted_class_id"])
            rows.append({
                "image_path": r["image_path"],
                "true_id": true_id,
                "pred_id": pred_id,
                "true": full_names.get(true_id, r["true_class"]) if full_names else r["true_class"],
                "pred": full_names.get(pred_id, r["predicted_class"]) if full_names else r["predicted_class"],
                "correct": r["correct"].strip().lower() in ("true", "1"),
                "confidence": float(r["top1_confidence_percent"]),
            })
    return rows


def resolve_image(path, image_root):
    """Find the image on this computer.

    The CSV stores the absolute path from the machine that ran train.py (often a
    Windows path). If that path does not exist here, rebuild it from the part that
    starts at the split folder ('val/...' or 'train/...') under image_root.
    """
    if os.path.isfile(path):
        return path
    normalized = path.replace("\\", "/")
    match = re.search(r"(?:^|/)((?:val|train|test)/.+)$", normalized)
    if match and image_root:
        candidate = os.path.join(image_root, *match.group(1).split("/"))
        if os.path.isfile(candidate):
            return candidate
    return None


def find_class(name, class_ids):
    """Accept a full name or any unambiguous part of one; return the class id."""
    exact = [i for i, n in class_ids.items() if n == name]
    if exact:
        return exact[0]
    partial = [i for i, n in class_ids.items() if name in n]
    if len(partial) == 1:
        return partial[0]
    if not partial:
        raise SystemExit(f"No class matches '{name}'.")
    options = ", ".join(sorted(class_ids[i] for i in partial))
    raise SystemExit(f"'{name}' is ambiguous; did you mean one of: {options}")


def save_cases_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "true_class", "predicted_class", "correct", "confidence_percent"])
        for r in rows:
            writer.writerow([r["image_path"], r["true"], r["pred"], r["correct"], f"{r['confidence']:.2f}"])
    print(f"Saved {path}")


def save_grid(rows, title, path, image_root, cols=4):
    if not rows:
        print(f"No cases for: {title}")
        return
    rows_n = (len(rows) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(3.0 * cols, 3.6 * rows_n), squeeze=False,
                             layout="constrained")
    missing = 0
    for ax, r in zip(axes.flat, rows):
        image_path = resolve_image(r["image_path"], image_root)
        if image_path:
            ax.imshow(Image.open(image_path).convert("RGB"))
        else:
            missing += 1
            ax.text(0.5, 0.5, "image not found", ha="center", va="center", fontsize=9, color="#555555")
        mark = "Correct" if r["correct"] else "Wrong"
        ax.set_title(f"{mark}: predicted {r['pred']} ({r['confidence']:.0f}%)\ntrue: {r['true']}",
                     fontsize=8.5, color="#1f1f1f")
        ax.axis("off")
    for ax in list(axes.flat)[len(rows):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")
    if missing:
        print(f"  {missing} image(s) not found; pass --image_root (the folder that contains val/).")


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", default=DEFAULT_PREDICTIONS,
                   help=f"A *_test_predictions.csv from train.py (default: {DEFAULT_PREDICTIONS})")
    p.add_argument("--data_root", default=None,
                   help="MiniPlaces folder containing data/categories.txt (for full class names)")
    p.add_argument("--image_root", default=None,
                   help="Folder containing val/ and train/ (default: <data_root>/images)")
    p.add_argument("--out_dir", default=os.path.join("figures", "cases"))
    p.add_argument("--n", type=int, default=8, help="Images per grid (default 8)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--summary", action="store_true", help="Most confident successes and failures")
    mode.add_argument("--top_pairs", type=int, metavar="N", help="List the N most frequent confusions")
    mode.add_argument("--pair", nargs=2, metavar=("TRUE", "PRED"), help="Images of TRUE predicted as PRED")
    mode.add_argument("--cls", metavar="NAME", help="Successes and failures for one class")
    args = p.parse_args()

    full_names = read_full_class_names(args.data_root) if args.data_root else None
    if args.data_root and full_names is None:
        print("categories.txt not found under --data_root; using the class names in the CSV.")
    image_root = args.image_root or (os.path.join(args.data_root, "images") if args.data_root else None)
    rows = read_predictions(args.predictions, full_names)
    class_ids = {r["true_id"]: r["true"] for r in rows}
    class_ids.update({r["pred_id"]: r["pred"] for r in rows if r["pred_id"] not in class_ids})
    support = Counter(r["true_id"] for r in rows)
    # Name outputs after the run folder (e.g. logreg_seed42), else after the file.
    run = os.path.basename(os.path.dirname(os.path.abspath(args.predictions))) or \
        os.path.splitext(os.path.basename(args.predictions))[0].replace("_test_predictions", "")
    os.makedirs(args.out_dir, exist_ok=True)
    accuracy = 100 * sum(r["correct"] for r in rows) / len(rows)
    print(f"{args.predictions}: {len(rows)} images, top-1 {accuracy:.2f}%")

    if args.top_pairs:
        pairs = Counter((r["true_id"], r["pred_id"]) for r in rows if not r["correct"])
        path = os.path.join(args.out_dir, f"{run}_top_confusions.csv")
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["true_class", "predicted_class", "count", "percent_of_true_class"])
            print(f"\n{'true class':32s} {'predicted as':32s} {'count':>5s} {'% of class':>10s}")
            for (t, q), count in pairs.most_common(args.top_pairs):
                share = 100 * count / support[t]
                writer.writerow([class_ids[t], class_ids[q], count, f"{share:.1f}"])
                print(f"{class_ids[t]:32s} {class_ids[q]:32s} {count:5d} {share:9.1f}%")
        print(f"\nSaved {path}")

    elif args.pair:
        t, q = find_class(args.pair[0], class_ids), find_class(args.pair[1], class_ids)
        cases = sorted((r for r in rows if r["true_id"] == t and r["pred_id"] == q),
                       key=lambda r: -r["confidence"])
        print(f"{class_ids[t]} -> {class_ids[q]}: {len(cases)} of {support[t]} images")
        name = f"{run}_{slug(class_ids[t])}_as_{slug(class_ids[q])}"
        save_grid(cases[:args.n], f"True {class_ids[t]}, predicted {class_ids[q]} "
                                  f"({len(cases)} of {support[t]} test images)",
                  os.path.join(args.out_dir, name + ".png"), image_root)
        save_cases_csv(cases, os.path.join(args.out_dir, name + ".csv"))

    elif args.cls:
        c = find_class(args.cls, class_ids)
        own = [r for r in rows if r["true_id"] == c]
        hits = sorted((r for r in own if r["correct"]), key=lambda r: -r["confidence"])
        misses = sorted((r for r in own if not r["correct"]), key=lambda r: -r["confidence"])
        wrong_as = Counter(r["pred"] for r in misses).most_common(3)
        predicted_as_c = sum(r["pred_id"] == c for r in rows)
        print(f"{class_ids[c]}: recall {100 * len(hits) / len(own):.1f}% ({len(hits)}/{len(own)}), "
              f"predicted {predicted_as_c} times; most often mistaken for: "
              + ", ".join(f"{n} ({k})" for n, k in wrong_as))
        half = max(1, args.n // 2)
        picked = hits[:half] + misses[:args.n - min(half, len(hits))]
        name = f"{run}_{slug(class_ids[c])}"
        save_grid(picked, f"{class_ids[c]}: recall {100 * len(hits) / len(own):.0f}%",
                  os.path.join(args.out_dir, name + ".png"), image_root)
        save_cases_csv(own, os.path.join(args.out_dir, name + ".csv"))

    else:
        hits = sorted((r for r in rows if r["correct"]), key=lambda r: -r["confidence"])
        misses = sorted((r for r in rows if not r["correct"]), key=lambda r: -r["confidence"])
        for label, cases in (("successes", hits), ("failures", misses)):
            name = f"{run}_confident_{label}"
            save_grid(cases[:args.n], f"Most confident {label} ({run})",
                      os.path.join(args.out_dir, name + ".png"), image_root)
            save_cases_csv(cases[:args.n], os.path.join(args.out_dir, name + ".csv"))


if __name__ == "__main__":
    main()