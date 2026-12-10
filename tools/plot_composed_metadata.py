#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


TASKS = [
    "ambient_scale",
    "global_diffuse",
    "add_light",
    "in_scene_light",
]
COLORS = ["#4477AA", "#EE6677", "#228833", "#AA3377"]
RGB_COLORS = ["#CC4444", "#339966", "#4477CC"]


def numbers(values):
    """Convert scalar values to finite floats; ignore missing/invalid values."""
    result = []
    for value in values:
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            result.append(value)
    return np.asarray(result, dtype=float)


def empty(ax, title):
    ax.set_title(title)
    ax.text(
        0.5, 0.5, "No valid data",
        transform=ax.transAxes, ha="center", va="center",
    )
    ax.set_xticks([])
    ax.set_yticks([])


def hist(ax, values, title, xlabel, bins=30, ecdf=True):
    values = numbers(values)
    if not len(values):
        empty(ax, title)
        return

    ax.hist(values, bins=bins, color=COLORS[0], alpha=0.75)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.2)

    p5, p50, p95 = np.percentile(values, [5, 50, 95])
    stats = (
        f"N={len(values):,}  mean={values.mean():.4g}\n"
        f"min={values.min():.4g}  max={values.max():.4g}\n"
        f"P5={p5:.4g}  P50={p50:.4g}  P95={p95:.4g}"
    )
    ax.text(
        0.02, 0.98, stats, transform=ax.transAxes,
        ha="left", va="top", fontsize=8,
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"),
    )

    if ecdf:
        # Collapse ties while retaining their exact cumulative probability.
        x, counts = np.unique(values, return_counts=True)
        right = ax.twinx()
        right.step(
            x, np.cumsum(counts) / len(values),
            where="post", color=COLORS[1],
            linestyle=":", linewidth=1.7,
        )
        right.set_ylim(0, 1.02)
        right.set_ylabel("ECDF", color=COLORS[1])


def bars(ax, labels, counts, title, percentages=False):
    if not labels:
        empty(ax, title)
        return
    counts = np.asarray(counts)
    x = np.arange(len(labels))
    ax.bar(x, counts, color=COLORS[0])
    ax.set_xticks(x)
    ax.set_xticklabels(
        [str(v) for v in labels],
        rotation=30 if len(labels) > 4 else 0,
        ha="right" if len(labels) > 4 else "center",
    )
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
    total = counts.sum()
    for i, count in enumerate(counts):
        label = f"{count:,}"
        if percentages:
            label += f"\n{count / total:.1%}" if total else "\n0%"
        ax.annotate(
            label, (i, count), xytext=(0, 4),
            textcoords="offset points", ha="center", fontsize=8,
        )
    ax.set_ylim(0, max(float(counts.max()) * 1.25, 1))


def discrete(ax, values, title):
    values = numbers(values)
    counts = Counter(values.tolist())
    labels = sorted(counts)
    bars(ax, [f"{v:g}" for v in labels],
         [counts[v] for v in labels], title)


def rgb_hist(ax, items, title):
    arrays = [numbers(item.get(key) for item in items) for key in ("r", "g", "b")]
    valid = [v for v in arrays if len(v)]
    if not valid:
        empty(ax, title)
        return
    edges = np.histogram_bin_edges(np.concatenate(valid), bins=30)
    for label, color, values in zip(("R", "G", "B"), RGB_COLORS, arrays):
        if len(values):
            ax.hist(
                values, bins=edges, histtype="step", linewidth=1.8,
                color=color, label=f"{label}: N={len(values):,}, mean={values.mean():.3f}",
            )
    ax.set_title(title)
    ax.set_xlabel("Channel multiplier")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)


def pairs(items, xkey, ykey):
    result = []
    for item in items:
        v = numbers([item.get(xkey), item.get(ykey)])
        if len(v) == 2:
            result.append(v)
    return np.asarray(result).reshape(-1, 2)


def scatter(ax, items, xkey, ykey, title):
    xy = pairs(items, xkey, ykey)
    if not len(xy):
        empty(ax, title)
        return
    # Only scatter plots are subsampled; all distribution statistics use all data.
    shown = xy
    if len(xy) > 20000:
        rng = np.random.default_rng(42)
        shown = xy[rng.choice(len(xy), 20000, replace=False)]
    ax.scatter(shown[:, 0], shown[:, 1], s=5, alpha=0.15, rasterized=True)
    ax.set_title(f"{title}\nN={len(xy):,}; plotted={len(shown):,}")
    ax.set_xlabel(xkey)
    ax.set_ylabel(ykey)
    ax.grid(alpha=0.2)


def heatmap(ax, items, xkey, ykey, title):
    xy = pairs(items, xkey, ykey)
    if not len(xy):
        empty(ax, title)
        return
    result = ax.hist2d(xy[:, 0], xy[:, 1], bins=30, cmap="viridis")
    ax.figure.colorbar(result[3], ax=ax, label="Count")
    ax.set_title(title)
    ax.set_xlabel(xkey)
    ax.set_ylabel(ykey)


def save(fig, directory, filename, title):
    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = directory / filename
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def coefficients(items):
    result = []
    for item in items:
        keys = ["r", "g", "b", "intensity"]
        values = numbers(item.get(key) for key in keys)
        if len(values) != len(keys):
            continue
        result.append(values[:3] * values[3])
    return np.asarray(result).reshape(-1, 3)


def chroma_peaks(items):
    """max(R, G, B) per light; must be ~1 because colours are chromaticities."""
    peaks = []
    for item in items:
        values = numbers(item.get(key) for key in ("r", "g", "b"))
        if len(values) != 3:
            continue
        peaks.append(float(values.max()))
    return np.asarray(peaks)


def coefficient_channels(ax, values, title):
    if not len(values):
        empty(ax, title)
        return
    edges = np.histogram_bin_edges(values.ravel(), bins=40)
    for i, (label, color) in enumerate(zip(("R", "G", "B"), RGB_COLORS)):
        ax.hist(
            values[:, i], bins=edges, histtype="step",
            linewidth=1.7, label=label, color=color,
        )
    ax.set_title(title)
    ax.set_xlabel("Effective channel coefficient")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(alpha=0.2)


def plot_group(records, directory, group_name):
    directory.mkdir(parents=True, exist_ok=True)
    by_task = defaultdict(list)
    for record in records:
        by_task[record["task"]].append(record["control"])

    ambient = by_task["ambient_scale"]
    diffuse = by_task["global_diffuse"]
    fixture = by_task["in_scene_light"]
    add = by_task["add_light"]
    light_lists = [
        [v for v in c.get("lights", []) if isinstance(v, dict)]
        if isinstance(c.get("lights", []), list) else []
        for c in add
    ]
    lights = [light for group in light_lists for light in group]

    # 1. Overview
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    task_counts = Counter(r["task"] for r in records)
    bars(axes[0, 0], TASKS, [task_counts[t] for t in TASKS],
         "Task distribution (samples)", percentages=True)

    scene_counts = Counter(str(r.get("scene_id", "UNKNOWN")) for r in records)
    hist(axes[0, 1], scene_counts.values(),
         "Samples per observed scene", "Samples per scene")

    top = scene_counts.most_common(20)
    bars(axes[1, 0], [k for k, _ in top], [v for _, v in top],
         "Top 20 scenes by sample count")
    axes[1, 0].tick_params(axis="x", labelsize=7, rotation=75)

    axes[1, 1].axis("off")
    axes[1, 1].text(
        0.03, 0.95,
        f"Group: {group_name}\n\n"
        f"Metadata samples: {len(records):,}\n"
        f"Observed scenes: {len(scene_counts):,}\n"
        f"Add-light samples: {len(add):,}\n"
        f"Individual add-light sources: {len(lights):,}\n"
        f"In-scene-light samples: {len(fixture):,}\n\n"
        "Only exported metadata is counted.\n"
        "Unvisited scenes are not represented.\n"
        "Exports may include DataLoader-prefetched samples.\n"
        "Light parameters are counted per light, not per image.",
        va="top", fontsize=11,
    )
    save(fig, directory, "01_overview.png", f"{group_name} | Overview")

    # 2. Ambient scale
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    scales = numbers(c.get("scale") for c in ambient)
    hist(axes[0], scales, "Ambient scale", "scale")
    hist(axes[1], np.abs(scales - 1),
         "Distance from unchanged scale", "|scale - 1|")
    save(fig, directory, "02_ambient_scale.png",
         f"{group_name} | Ambient scale")

    # 3. Global diffuse: fill multiplier and the band it used.
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    strengths = numbers(c.get("fill_strength") for c in diffuse)
    hist(axes[0, 0], strengths, "Fill strength (multiplier)", "fill_strength")
    discrete(axes[0, 1], (c.get("fill_index") for c in diffuse), "Fill band index")
    bands = sorted({int(c["fill_index"]) for c in diffuse if c.get("fill_index") is not None})
    if bands:
        grouped = [
            numbers(c.get("fill_strength") for c in diffuse if int(c.get("fill_index", -1)) == band)
            for band in bands
        ]
        axes[1, 0].hist(grouped, bins=20, label=[f"band {band}" for band in bands])
        axes[1, 0].legend(fontsize=8)
    else:
        empty(axes[1, 0], "Fill strength per band")
    axes[1, 0].set_title("Fill strength per band")
    axes[1, 0].set_xlabel("fill_strength")
    axes[1, 0].set_ylabel("Count")
    xy = pairs(diffuse, "fill_index", "fill_strength")
    if len(xy):
        ax = axes[1, 1]
        ax.scatter(xy[:, 0], xy[:, 1], s=6, alpha=0.35)
        ax.set_xlabel("fill_index")
        ax.set_ylabel("fill_strength")
        ax.set_title("Band / strength coverage (should be a rectangle)")
    else:
        empty(axes[1, 1], "Band / strength coverage")
    save(fig, directory, "03_global_diffuse.png",
         f"{group_name} | Global diffuse")

    # 4. Add light: parameter distributions count individual lights.
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    ax = axes.ravel()
    discrete(ax[0], [len(v) for v in light_lists], "Lights per sample")
    hist(ax[1], (v.get("intensity") for v in lights),
         "Intensity per light", "intensity")
    rgb_hist(ax[2], lights, "RGB per light")
    for i, key in enumerate(("x", "y", "z"), start=3):
        hist(ax[i], (v.get(key) for v in lights),
             f"Camera-space {key}", key)
    scatter(ax[6], lights, "x", "y", "Light positions: XY")
    scatter(ax[7], lights, "x", "z", "Light positions: XZ")
    hist(ax[8], chroma_peaks(lights),
         "max(R,G,B) per light (chromaticity check)", "max(R,G,B)")
    save(fig, directory, "04_add_light.png",
         f"{group_name} | Add light")

    # 5. In-scene light
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    ax = axes.ravel()
    hist(ax[0], (v.get("intensity") for v in fixture), "Intensity", "intensity")
    hist(ax[1], chroma_peaks(fixture), "max(R,G,B) (chromaticity check)", "max(R,G,B)")
    rgb_hist(ax[2], fixture, "Fixture RGB")
    coeff_fixture = coefficients(fixture)
    hist(ax[3], coeff_fixture.mean(axis=1),
         "Mean effective channel coefficient", "intensity × mean(R,G,B)")
    coeff_add_preview = coefficients(lights)
    if len(coeff_add_preview) and len(coeff_fixture):
        edges = np.histogram_bin_edges(
            np.concatenate([coeff_add_preview.mean(axis=1), coeff_fixture.mean(axis=1)]),
            bins=40,
        )
        ax[4].hist(coeff_add_preview.mean(axis=1), bins=edges, histtype="step",
                   linewidth=1.8, label="add_light (per light)")
        ax[4].hist(coeff_fixture.mean(axis=1), bins=edges, histtype="step",
                   linewidth=1.8, label="in_scene (per sample)")
        ax[4].legend(fontsize=8)
        ax[4].set_title("Effective coefficient: both light tasks")
        ax[4].set_xlabel("mean coefficient")
        ax[4].set_ylabel("Count")
    else:
        empty(ax[4], "Effective coefficient: both light tasks")
    ax[5].axis("off")
    save(fig, directory, "05_in_scene_light.png",
         f"{group_name} | In-scene light")

    # 6. Effective coefficients
    coeff_add = coefficients(lights)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    coefficient_channels(
        axes[0, 0], coeff_add,
        "Add light: intensity × RGB (per light)",
    )
    coefficient_channels(
        axes[0, 1], coeff_fixture,
        "In-scene: intensity × RGB (per sample)",
    )
    means = [
        ("Add light / per light", coeff_add.mean(axis=1), COLORS[0]),
        ("In-scene / per sample", coeff_fixture.mean(axis=1), COLORS[1]),
    ]
    valid = [values for _, values, _ in means if len(values)]
    if valid:
        edges = np.histogram_bin_edges(np.concatenate(valid), bins=40)
        for label, values, color in means:
            if not len(values):
                continue
            axes[1, 0].hist(
                values, bins=edges, density=True, histtype="step",
                linewidth=1.8, color=color,
                label=f"{label} (N={len(values):,})",
            )
            x, counts = np.unique(values, return_counts=True)
            axes[1, 1].step(
                x, np.cumsum(counts) / len(values),
                where="post", color=color, label=label,
            )
        axes[1, 0].set_title("Mean coefficient: normalized distributions")
        axes[1, 0].set_ylabel("Probability density")
        axes[1, 1].set_title("Mean coefficient: ECDF")
        axes[1, 1].set_ylabel("Fraction ≤ coefficient")
        axes[1, 1].set_ylim(0, 1.02)
        for ax in axes[1]:
            ax.set_xlabel("Mean effective channel coefficient")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
    else:
        empty(axes[1, 0], "Normalized distributions")
        empty(axes[1, 1], "ECDF")
    save(fig, directory, "06_effective_coefficients.png",
         f"{group_name} | Effective coefficients (not image brightness)")


def load_groups(root):
    groups = defaultdict(list)
    skipped = 0
    split_names = {"train": "train", "val": "validation", "validation": "validation"}

    for path in sorted(root.rglob("metadata.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                raise ValueError("metadata must be an object")

            # Use the closest train/val/validation ancestor to identify export.
            split_dir = next(
                (p for p in path.parents if p.name.lower() in split_names),
                None,
            )
            raw_split = record.get("split")
            if raw_split is None and split_dir is not None:
                raw_split = split_dir.name
            split = split_names.get(str(raw_split).lower())
            if split is None:
                continue  # Exclude test and unknown splits.

            if record.get("task") not in TASKS:
                raise ValueError(f"unknown task: {record.get('task')}")
            if not isinstance(record.get("control"), dict):
                raise ValueError("control must be an object")

            export_dir = split_dir.parent if split_dir is not None else root
            # Keep nested export paths distinct.
            try:
                relative = export_dir.relative_to(root)
                export_key = relative if relative.parts else Path("_root")
            except ValueError:
                export_key = Path(export_dir.name)

            groups[(export_key, split)].append(record)
        except (OSError, ValueError, TypeError) as error:
            skipped += 1
            if skipped <= 10:
                print(f"Skip invalid metadata: {path}: {error}")

    print(f"Loaded {sum(map(len, groups.values())):,} metadata records; "
          f"groups={len(groups)}; invalid={skipped}")
    return groups


def main():
    parser = argparse.ArgumentParser(
        description="Plot training/validation composed-data metadata distributions."
    )
    parser.add_argument("--input", type=Path, required=True,
                        help="composed_data root directory")
    parser.add_argument("--output", type=Path, default=Path("/path/to/picture"))
    args = parser.parse_args()

    root = args.input.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Input directory does not exist: {root}")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
    })

    groups = load_groups(root)
    if not groups:
        parser.error("No valid train/val/validation metadata found.")

    for (export_key, split), records in sorted(
        groups.items(), key=lambda item: (str(item[0][0]), item[0][1])
    ):
        plot_group(
            records,
            output / export_key / split,
            f"{export_key} / {split}",
        )

    print(f"Done. Output directory: {output}")


if __name__ == "__main__":
    main()