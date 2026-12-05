#!/usr/bin/env python3
"""Plot validation metrics from two training metrics CSVs."""

import argparse
import csv
import math
from html import escape
from pathlib import Path
import xml.etree.ElementTree as ET


COLORS = ("#2563eb", "#ea580c")
WIDTH = 1200
HEIGHT = 720
LEFT = 110
RIGHT = 75
TOP = 135
BOTTOM = 105


def read_metrics(path: Path) -> list[dict[str, float | int]]:
    required = {"epoch", "val_loss", "val_top1", "val_top5", "val_macro_f1"}
    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain columns: {', '.join(sorted(required))}")

        rows = []
        for line_number, row in enumerate(reader, start=2):
            try:
                epoch = int(row["epoch"])
                val_loss = float(row["val_loss"])
                val_top1 = float(row["val_top1"])
                val_top5 = float(row["val_top5"])
                val_macro_f1 = float(row["val_macro_f1"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number} has invalid metric values") from error

            fractions = (val_top1, val_top5, val_macro_f1)
            if epoch < 1 or not math.isfinite(val_loss) or not all(
                math.isfinite(value) for value in fractions
            ):
                raise ValueError(f"{path}:{line_number} has out-of-range metric values")
            if val_loss < 0 or any(not 0 <= value <= 1 for value in fractions):
                raise ValueError(f"{path}:{line_number} has out-of-range metric values")
            rows.append(
                {
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_top1": val_top1,
                    "val_top5": val_top5,
                    "val_macro_f1": val_macro_f1,
                }
            )

    if not rows:
        raise ValueError(f"{path} contains no epoch metrics")
    if [row["epoch"] for row in rows] != sorted({row["epoch"] for row in rows}):
        raise ValueError(f"{path} epochs must be unique and in ascending order")
    return rows


def create_chart(
    runs: list[tuple[str, list[dict[str, float | int]]]],
    metric: str,
    title: str,
    y_label: str,
    output_path: Path,
    *,
    percent: bool = False,
) -> None:
    values = [
        float(row[metric]) * (100 if percent else 1)
        for _, rows in runs
        for row in rows
    ]
    if percent:
        y_min = 0.0
        y_max = max(5.0, math.ceil(max(values) / 5) * 5)
        y_ticks = [float(tick) for tick in range(0, int(y_max) + 1, 5)]
    else:
        low, high = min(values), max(values)
        padding = max((high - low) * 0.08, 0.05)
        y_min = max(0.0, math.floor((low - padding) / 0.25) * 0.25)
        y_max = math.ceil((high + padding) / 0.25) * 0.25
        if y_max <= y_min:
            y_max = y_min + 0.25
        step = (y_max - y_min) / 6
        y_ticks = [y_min + step * index for index in range(7)]

    epochs = [int(row["epoch"]) for row in runs[0][1]]
    plot_width = WIDTH - LEFT - RIGHT
    plot_height = HEIGHT - TOP - BOTTOM
    epoch_min, epoch_max = epochs[0], epochs[-1]

    def x_position(epoch: int) -> float:
        if epoch_min == epoch_max:
            return LEFT + plot_width / 2
        return LEFT + (epoch - epoch_min) / (epoch_max - epoch_min) * plot_width

    def y_position(value: float) -> float:
        return TOP + (y_max - value) / (y_max - y_min) * plot_height

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img">',
        f"<title>{escape(title)}</title>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#0f172a}"
        ".title{font-size:28px;font-weight:700}.subtitle{font-size:16px;fill:#475569}"
        ".axis{font-size:14px;fill:#334155}.legend{font-size:16px;font-weight:600}"
        ".grid{stroke:#dbe3ec;stroke-width:1}.axisline{stroke:#64748b;stroke-width:1.5}</style>",
        f'<text x="{WIDTH / 2}" y="48" text-anchor="middle" class="title">{escape(title)}</text>',
        f'<text x="{WIDTH / 2}" y="78" text-anchor="middle" class="subtitle">Validation metrics: {escape(runs[0][0])} vs {escape(runs[1][0])}</text>',
    ]

    for tick in y_ticks:
        y = y_position(tick)
        label = f"{tick:.0f}%" if percent else f"{tick:.2f}"
        svg.append(
            f'<line x1="{LEFT}" y1="{y:.1f}" x2="{LEFT + plot_width}" y2="{y:.1f}" class="grid"/>'
        )
        svg.append(
            f'<text x="{LEFT - 14}" y="{y + 5:.1f}" text-anchor="end" class="axis">{label}</text>'
        )

    svg.extend(
        [
            f'<line x1="{LEFT}" y1="{TOP}" x2="{LEFT}" y2="{TOP + plot_height}" class="axisline"/>',
            f'<line x1="{LEFT}" y1="{TOP + plot_height}" x2="{LEFT + plot_width}" y2="{TOP + plot_height}" class="axisline"/>',
        ]
    )

    tick_stride = max(1, math.ceil((len(epochs) - 1) / 7))
    epoch_ticks = epochs[::tick_stride]
    if epochs[-1] not in epoch_ticks:
        epoch_ticks.append(epochs[-1])
    for epoch in epoch_ticks:
        x = x_position(epoch)
        svg.append(
            f'<line x1="{x:.1f}" y1="{TOP + plot_height}" x2="{x:.1f}" y2="{TOP + plot_height + 6}" class="axisline"/>'
        )
        svg.append(
            f'<text x="{x:.1f}" y="{TOP + plot_height + 27}" text-anchor="middle" class="axis">{epoch}</text>'
        )

    svg.extend(
        [
            f'<text x="{LEFT + plot_width / 2}" y="{HEIGHT - 30}" text-anchor="middle" class="axis">Epoch</text>',
            f'<text x="28" y="{TOP + plot_height / 2}" text-anchor="middle" class="axis" transform="rotate(-90 28 {TOP + plot_height / 2})">{escape(y_label)}</text>',
        ]
    )

    for run_index, (label, rows) in enumerate(runs):
        color = COLORS[run_index]
        points = []
        for row in rows:
            value = float(row[metric]) * (100 if percent else 1)
            points.append((x_position(int(row["epoch"])), y_position(value)))

        point_string = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        svg.append(
            f'<polyline points="{point_string}" fill="none" stroke="{color}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        for x, y in points:
            svg.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>'
            )

        legend_y = TOP + 20 + run_index * 30
        svg.extend(
            [
                f'<line x1="{LEFT + 24}" y1="{legend_y}" x2="{LEFT + 58}" y2="{legend_y}" stroke="{color}" stroke-width="4"/>',
                f'<circle cx="{LEFT + 41}" cy="{legend_y}" r="4" fill="{color}"/>',
                f'<text x="{LEFT + 68}" y="{legend_y + 5}" class="legend">{escape(label)}</text>',
            ]
        )

    note = (
        "Higher is better; top-1 accuracy is shown as a percentage."
        if percent
        else f"Lower is better; y-axis starts at {y_min:.2f}."
    )
    svg.extend(
        [
            f'<text x="{LEFT}" y="{HEIGHT - 58}" class="subtitle">{note}</text>',
            "</svg>",
        ]
    )

    content = "\n".join(svg)
    ET.fromstring(content)
    output_path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate validation metric comparison charts from two metrics CSVs."
    )
    parser.add_argument("metrics_csv", nargs=2, type=Path, metavar=("CSV_A", "CSV_B"))
    parser.add_argument(
        "--labels",
        nargs=2,
        default=("Run A", "Run B"),
        metavar=("LABEL_A", "LABEL_B"),
        help="Legend labels corresponding to CSV_A and CSV_B.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/cnn_lr_comparison"),
        help="Directory for the generated SVG charts.",
    )
    args = parser.parse_args()

    first, second = (read_metrics(path) for path in args.metrics_csv)
    first_epochs = [row["epoch"] for row in first]
    second_epochs = [row["epoch"] for row in second]
    if first_epochs != second_epochs:
        parser.error("Both metrics CSVs must contain the same epoch sequence.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs = [(args.labels[0], first), (args.labels[1], second)]
    create_chart(
        runs,
        "val_loss",
        "Validation Loss Comparison",
        "Validation cross-entropy loss",
        args.output_dir / "cnn_validation_loss_comparison.svg",
    )
    create_chart(
        runs,
        "val_top1",
        "Validation Top-1 Accuracy Comparison",
        "Validation top-1 accuracy",
        args.output_dir / "cnn_validation_top1_comparison.svg",
        percent=True,
    )
    create_chart(
        runs,
        "val_top5",
        "Validation Top-5 Accuracy Comparison",
        "Validation top-5 accuracy",
        args.output_dir / "cnn_validation_top5_comparison.svg",
        percent=True,
    )
    create_chart(
        runs,
        "val_macro_f1",
        "Validation Macro-F1 Comparison",
        "Validation macro-F1",
        args.output_dir / "cnn_validation_macro_f1_comparison.svg",
        percent=True,
    )
    print(f"Saved four validation metric charts to {args.output_dir}")


if __name__ == "__main__":
    main()
