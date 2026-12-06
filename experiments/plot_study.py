"""Render the released experiment panels using the paper's display conventions."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments._metrics import METRICS
from experiments._text_stats import paired_encoder_bootstrap
from experiments.run_text import TASKS, benchmark_context_ids, read_benchmark

TEXT_BOOTSTRAP_SEED = 20261019
TEXT_TARGETS = ("temperature", "ABS-HDS")

LABELS = {
    "PLDiv": "PLDiv", "Vendi": "Vendi Score", "DCScore": "DCScore",
    "AvgPairDist": "Average Pairwise\nDistance", "MeanNNDistance": "Mean Nearest-Neighbor\nDistance",
    "Distinct2": "Distinct-2", "InvSelfBLEU": "Inv. Self-BLEU",
}
COLORS = dict(zip(LABELS, ("#1f77b4", "#ff7f0e", "#d62728", "#9467bd", "#17becf", "#8c564b", "#e377c2")))
MARKERS = dict(zip(LABELS, ("o", "s", "D", "P", "X", "p", "h")))
STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
}


def curve(ax, values, metric, target, *, linewidth=1.5, markersize=3.4, alpha=.12):
    agg = values.groupby(target)[metric].agg(["mean", "std"])
    x, raw_means = agg.index.to_numpy(), agg["mean"].to_numpy()
    span = np.ptp(raw_means)
    means = (raw_means - raw_means.min()) / span if span else np.zeros(len(x))
    sd = agg["std"].fillna(0).to_numpy() / span if span else np.zeros(len(x))
    color = COLORS[metric]
    ax.fill_between(x, means - sd, means + sd, color=color, alpha=alpha, linewidth=0)
    (line,) = ax.plot(
        x, means, color=color, marker=MARKERS[metric], markersize=markersize, linewidth=linewidth,
        zorder=4 if metric == "PLDiv" else 3,
    )
    return line


def plot_instruction(values: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    metrics = [metric for metric in (*METRICS, "Distinct2", "InvSelfBLEU") if metric in values]
    summary = summary.set_index("metric")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.45), sharex=True, sharey=True)
        for index, ax in enumerate(axes.ravel()):
            if index >= len(metrics):
                ax.set_visible(False)
                continue
            metric = metrics[index]
            record = summary.loc[metric]
            curve(ax, values, metric, "target_nonredundant_fraction")
            ax.set_title(LABELS[metric], fontsize=8, pad=2)
            ax.set(ylim=(-.05, 1.06), xticks=np.arange(.3, 1.01, .1), yticks=np.arange(0, 1.01, .2))
            ax.tick_params(labelsize=6.5, length=2.2, width=.7, pad=1.7)
            ax.tick_params(axis="x", labelbottom=index + axes.shape[1] >= len(metrics))
            ax.grid(axis="y", color="#c9c9c9", linestyle="--", linewidth=.5)
            ax.text(.03, .98,
                rf"$r={record.pearson_mean:.3f}\pm{record.pearson_sd:.3f}$" "\n"
                rf"$\rho={record.spearman_mean:.3f}\pm{record.spearman_sd:.3f}$",
                transform=ax.transAxes, va="top", fontsize=7, linespacing=1,
                bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": .85, "pad": 1},
            )
        fig.supxlabel(r"Non-redundant anchor fraction ($1-\eta$)", fontsize=9, y=.023)
        fig.supylabel("Metric value (min-max normalized)", fontsize=9, x=.007)
        fig.subplots_adjust(left=.073, right=.997, bottom=.13, top=.933, hspace=.42, wspace=.143)
        fig.savefig(path)
        plt.close(fig)


def plot_images(resnet: Path, inception: Path, path: Path) -> None:
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3695))
        for ax, output, title in zip(axes, (resnet, inception), ("ResNet-18 Embeddings", "Inception-v3 Embeddings")):
            values = pd.read_csv(output / "values.csv")
            stats = pd.read_csv(output / "correlations.csv").set_index("metric")
            for metric in METRICS:
                if metric not in values:
                    continue
                row = stats.loc[metric]
                line = curve(
                    ax, values, metric, "target_class_count",
                    linewidth=1.8 if metric == "PLDiv" else 1.25, markersize=3.8, alpha=.10,
                )
                label = {"AvgPairDist": "APD", "MeanNNDistance": "MNN"}.get(metric, LABELS[metric])
                line.set_label(rf"{label} ($r={row.pearson_mean:.3f}$, $\rho={row.spearman_mean:.3f}$)")
            ax.legend(
                loc="lower right", fontsize=7.3, facecolor="white", edgecolor="#bdbdbd",
                framealpha=.95, labelspacing=.24, handlelength=1.7, handletextpad=.35,
            )
            ax.set(xlabel="Number of classes", ylim=(-.05, 1.05), yticks=np.arange(0, 1.01, .2))
            ax.set_title(title, fontsize=11, pad=4)
            ax.tick_params(labelsize=8.2, length=2.5, width=.7, pad=2)
            ax.grid(axis="y", color="#c9c9c9", linestyle="--", linewidth=.5)
        axes[0].set_ylabel("Metric value (min–max normalized)")
        fig.subplots_adjust(left=.083, right=.994, bottom=.15, top=.898, wspace=.22)
        fig.savefig(path)
        plt.close(fig)


def text_macro_intervals(outputs: list[Path], repeats: int, data: Path | None = None) -> dict:
    """Bootstrap statistics with each task's contexts shared across targets and encoders."""
    frames = [pd.read_csv(path / "values.csv", dtype={"sample_id": str}) for path in outputs]
    identifiers = ["task", "target_name", "target", "source_file", "row_index", "sample_id"]
    original = frames[0][identifiers]
    if any(not frame[identifiers].equals(original) for frame in frames[1:]):
        raise ValueError("All text encoders must use the same ordered decTest rows.")
    with_context = [frame["context_id"].to_numpy(int) for frame in frames if "context_id" in frame]
    if with_context:
        context_ids = with_context[0]
        if any(not np.array_equal(other, context_ids) for other in with_context[1:]):
            raise ValueError("All text encoders must agree on the exact-context IDs.")
    elif data is not None:
        benchmark = read_benchmark(data)
        context_lookup = benchmark_context_ids(benchmark)
        context_ids = np.empty(len(original), dtype=int)
        for key, rows in original.groupby(["task", "target_name"]).indices.items():
            path, frame = benchmark[key]
            rows_in_file = original["row_index"].to_numpy()[rows]
            if (
                not original["source_file"].iloc[rows].eq(path.name).all()
                or not np.array_equal(original["sample_id"].iloc[rows], frame["sample_id"].iloc[rows_in_file])
            ):
                raise ValueError("Text output rows do not match the supplied decTest CSVs.")
            context_ids[rows] = context_lookup[key][rows_in_file]
    else:
        raise ValueError("Earlier text outputs need --data pointing to the six decTest CSVs for figure intervals.")

    rows_by_group = original.groupby(["task", "target_name"]).indices
    draws_by_group = {}
    for task_index, task in enumerate(TASKS):
        task_rows = np.concatenate([rows_by_group[task, target] for target in TEXT_TARGETS])
        union = np.unique(context_ids[task_rows])
        rng = np.random.default_rng(np.random.SeedSequence([TEXT_BOOTSTRAP_SEED, task_index]))
        cluster_counts = rng.multinomial(len(union), np.full(len(union), 1 / len(union)), size=repeats)
        for target in TEXT_TARGETS:
            key = task, target
            rows = rows_by_group[key]
            counts = cluster_counts[:, np.searchsorted(union, context_ids[rows])]
            scores = np.stack([frame.iloc[rows][list(METRICS)].to_numpy().T for frame in frames])
            draws_by_group[key] = paired_encoder_bootstrap(
                scores, original["target"].iloc[rows].to_numpy(float), counts,
            )
    draws_by_group[("overall", "overall")] = np.mean(list(draws_by_group.values()), axis=0)
    return {key: np.nanquantile(draws, [.025, .975], axis=0) for key, draws in draws_by_group.items()}


def plot_text(summaries: list[Path], path: Path, bootstrap: int = 1000, data: Path | None = None) -> None:
    stats = pd.concat([pd.read_csv(item / "correlations.csv") for item in summaries], ignore_index=True)
    group = ["task", "target_name", "metric"]
    if stats.duplicated(["model", *group]).any():
        raise ValueError("Supply each encoder output once.")
    aggregate = stats.groupby(group).mean(numeric_only=True)
    overall = aggregate.groupby("metric").mean()
    groups = [(task, target) for target in TEXT_TARGETS for task in TASKS]
    intervals = text_macro_intervals(summaries, bootstrap, data=data) if bootstrap else {}
    groups.append(("overall", "overall"))
    metric_labels = {
        **LABELS, "AvgPairDist": "Average pairwise distance",
        "MeanNNDistance": "Mean nearest-neighbor distance",
    }
    marker_overrides = {"DCScore": "^"}
    metric_center = (len(METRICS) - 1) / 2
    with plt.rc_context({"font.family": "sans-serif", "font.size": 8.5, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 5.12))
        for statistic_index, (ax, statistic, title) in enumerate(zip(
            axes, ("pearson", "spearman"), (r"(a) Pearson $r$", r"(b) Spearman $\rho$"),
        )):
            key = statistic + "_mean"
            ax.axhspan(5.5, 6.5, color="#ecf1f5", zorder=0)
            for index, group_key in enumerate(groups):
                if index:
                    ax.axhline(index - .5, color="#d7e0e9", linewidth=.6)
                rows = (aggregate.loc[group_key] if group_key[0] != "overall" else overall).reindex(METRICS)
                maximum = rows[key].max()
                for offset, (metric, row) in enumerate(rows.iterrows()):
                    value = row[key]
                    level = index + (offset - metric_center) * .159
                    color, marker = COLORS[metric], marker_overrides.get(metric, MARKERS[metric])
                    if bootstrap:
                        low, high = intervals[group_key][:, offset, statistic_index]
                        if np.isfinite([low, high]).all():
                            ax.hlines(level, low, high, colors=color, linewidth=.6)
                            ax.vlines([low, high], level - .024, level + .024, colors=color, linewidth=.6)
                    ax.scatter(value, level, label=metric_labels[metric] if index == 0 else None,
                               color=color, marker=marker, s=9, linewidths=0)
                    text = ax.text(1.04, level, f"{value:.3f}", ha="left", va="center", fontsize=7,
                                   color="#253440", transform=ax.get_yaxis_transform())
                    if value == maximum:
                        text.set_fontweight("bold")
            ax.set_title(title, fontsize=9.5, fontweight="bold", pad=10)
            ax.set(xlim=(.4, 1.0), xticks=[.4, .6, .8, 1.0], ylim=(6.5, -.5))
            ax.grid(axis="x", color="#d7e0e9", linewidth=.6)
            ax.tick_params(length=2)
            for edge in ("left", "bottom"):
                ax.spines[edge].set(color="#a5b4c3", linewidth=.65)
            for edge in ("top", "right"):
                ax.spines[edge].set_visible(False)
            ax.set_yticks([])
        for index, (task, target) in enumerate(groups):
            label = "Overall" if index == 6 else rf"{task} ($\mathit{{{'dec' if target == 'temperature' else target}}}$)"
            axes[0].text(-.05, index, label, ha="right", va="center",
                         fontweight="bold" if index == 6 else "normal",
                         transform=axes[0].get_yaxis_transform())
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncols=len(METRICS), loc="upper center", fontsize=7, frameon=False,
                   handletextpad=.2, columnspacing=1)
        fig.subplots_adjust(left=.245, right=.93, top=.885, bottom=.06, wspace=.35)
        fig.savefig(path)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="study", required=True)
    for mode in ("instruction", "image", "text"):
        action = tasks.add_parser(mode)
        action.add_argument("--input", type=Path, nargs="+" if mode == "text" else (2 if mode == "image" else 1), required=True)
        action.add_argument("--output", type=Path, required=True)
        if mode == "text":
            action.add_argument("--bootstrap", type=int, default=1000, help="Paired context-bootstrap draws (0 omits whiskers).")
            action.add_argument("--data", type=Path, help="External decTest directory for older outputs without context IDs.")
    args = parser.parse_args()
    if args.study == "text" and args.bootstrap < 0:
        parser.error("Bootstrap draw count must be nonnegative.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.study == "instruction":
        output = args.input[0]
        plot_instruction(pd.read_csv(output / "values.csv"), pd.read_csv(output / "correlations.csv"), args.output)
    elif args.study == "image":
        plot_images(*args.input, args.output)
    else:
        plot_text(args.input, args.output, bootstrap=args.bootstrap, data=args.data)


if __name__ == "__main__":
    main()
