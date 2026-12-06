"""Score reasoning-collapse trajectories from external traces or graph distances."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from pldiv import compute_pldiv


KEYS = ["trial", "problem", "collapse_ratio"]
STRUCTURAL = ["PLDiv", "H1PLDiv", "H1Fraction", "Vendi", "DCScore",
              "AvgPairDist", "MeanNNDistance"]
LEXICAL = ["Distinct1", "Distinct2", "InvSelfBLEU"]
METRICS = STRUCTURAL + LEXICAL
EPSILON = 1e-12


def score_distances(distances: np.ndarray) -> dict[str, float]:
    """Evaluate all structural metrics on the same diameter-normalized graph."""
    distances = np.asarray(distances, dtype=np.float64)
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1] or len(distances) < 2:
        raise ValueError("Each trajectory distance matrix must be square with at least two nodes.")
    if not np.isfinite(distances).all() or np.any(distances < -1e-9):
        raise ValueError("Trajectory distances must be finite and nonnegative.")
    if not np.allclose(distances, distances.T) or not np.allclose(np.diag(distances), 0):
        raise ValueError("Trajectory distances must be symmetric with a zero diagonal.")
    distances = np.maximum((distances + distances.T) / 2, 0)
    np.fill_diagonal(distances, 0)
    diameter = float(distances.max())
    if diameter > EPSILON:
        distances /= diameter

    scores = {}
    for key, degree in (("PLDiv", 0), ("H1PLDiv", 1)):
        scores[key] = float(compute_pldiv(
            distances, distance_matrix=True, hom_deg=degree,
            max_edge_length=float(np.nextafter(max(float(distances.max()), EPSILON), np.inf)),
            max_dimension=degree + 1,
        ))
    total = scores["PLDiv"] + scores["H1PLDiv"]
    scores["H1Fraction"] = scores["H1PLDiv"] / total if total > EPSILON else 0.0

    kernel = np.exp(-0.5 * distances**2)
    spectrum = np.maximum(np.linalg.eigvalsh(kernel / len(kernel)), 0)
    probabilities = spectrum / spectrum.sum()
    probabilities = probabilities[probabilities > EPSILON]
    scores["Vendi"] = float(np.exp(-np.sum(probabilities * np.log(probabilities))))
    scores["DCScore"] = float(np.trace(softmax(kernel, axis=1)))

    scores["AvgPairDist"] = float(distances[np.triu_indices(len(distances), 1)].mean())
    np.fill_diagonal(distances, np.inf)
    scores["MeanNNDistance"] = float(distances.min(axis=1).mean())
    return scores


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"problem": str})


def validate_conditions(frame: pd.DataFrame) -> None:
    missing = set(KEYS).difference(frame)
    if missing:
        raise ValueError(f"Missing condition columns {sorted(missing)}")
    if frame.empty or frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError("Provide one complete row per trial, problem, and collapse ratio.")
    ratios = frame["collapse_ratio"]
    if not ratios.between(0, 1).all() or not {0.0, 1.0}.issubset(ratios):
        raise ValueError("Collapse ratios must be between 0 and 1 and include both endpoints.")
    expected = frame["trial"].nunique() * frame["problem"].nunique() * ratios.nunique()
    if len(frame) != expected:
        raise ValueError("Every trial must include the same problems and collapse ratios.")


def score_matrices(manifest: pd.DataFrame, directory: Path) -> pd.DataFrame:
    """Rescore externally provided NPZ archives using a condition manifest."""
    manifest = manifest.copy()
    validate_conditions(manifest)
    if "matrix_file" not in manifest:
        if "problem_index" not in manifest:
            raise ValueError("The manifest needs matrix_file or the legacy problem_index column.")
        manifest["matrix_file"] = [
            f"trial{trial}_problem{index}.npz"
            for trial, index in zip(manifest["trial"], manifest["problem_index"])
        ]
    if "matrix_key" not in manifest:
        manifest["matrix_key"] = manifest["collapse_ratio"].map(lambda ratio: f"p{ratio:g}")
    carry = [field for field in ("trial_seed", "realized_replacement_fraction") if field in manifest]
    rows = []
    for file, group in manifest.groupby("matrix_file", sort=False, dropna=False):
        with np.load(directory / file, allow_pickle=False) as matrices:
            for row in group[KEYS + carry + ["matrix_key"]].to_dict("records"):
                scores = score_distances(matrices[row.pop("matrix_key")])
                rows.append({**row, **scores})
    return pd.DataFrame(rows)


def summarize(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply the Figure 4 normalization and problem-level endpoint aggregation."""
    validate_conditions(frame)
    metrics = [metric for metric in METRICS if metric in frame]
    if not metrics or not np.isfinite(frame[metrics].to_numpy(dtype=float)).all():
        raise ValueError("Provide at least one complete finite reasoning metric column.")

    averaged = frame.groupby(["trial", "collapse_ratio"])[metrics].mean()
    baseline = averaged.xs(0.0, level="collapse_ratio")
    baseline = baseline.reindex(averaged.index.get_level_values("trial"))
    baseline.index = averaged.index
    normalized = averaged.divide(baseline.where(baseline.abs() > EPSILON))
    trial_curves = normalized.reset_index()
    long_curves = trial_curves.melt(
        id_vars=["trial", "collapse_ratio"], var_name="metric", value_name="value"
    )
    curves = long_curves.groupby(["metric", "collapse_ratio"], as_index=False).agg(
        mean=("value", "mean"), sd=("value", "std"), n_trials=("value", "count")
    )

    problem_means = frame.groupby(["problem", "collapse_ratio"])[metrics].mean()
    start = problem_means.xs(0.0, level="collapse_ratio")
    end = problem_means.xs(1.0, level="collapse_ratio")
    deltas = end - start
    starts = start.mean()
    mean_deltas = deltas.mean()
    endpoints = pd.DataFrame({
        "p0_mean": starts,
        "p1_mean": end.mean(),
        "percent_delta": 100 * mean_deltas.divide(starts.abs().where(starts.abs() > EPSILON)),
        "concordant_problems": (deltas.mul(np.sign(mean_deltas), axis="columns") > 0).sum(),
        "n_problems": len(start),
    }).rename_axis("metric").reset_index()
    return trial_curves, curves, endpoints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    scores = commands.add_parser("scores", help="Rebuild curves and endpoints from supplied metric rows.")
    scores.add_argument("--input", type=Path, required=True, help="CSV with trial, problem, collapse_ratio, and metric columns.")
    matrices = commands.add_parser("matrices", help="Compute metrics from supplied trajectory distances.")
    matrices.add_argument("--manifest", type=Path, required=True, help="CSV mapping conditions to NPZ files and array keys.")
    matrices.add_argument("--matrix-dir", type=Path, required=True)
    traces = commands.add_parser("traces", help="Build paper trajectory graphs from supplied steps and paraphrases.")
    traces.add_argument("--input", type=Path, required=True, help="JSONL with prototype and alternative traces plus replacements.")
    traces.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    traces.add_argument("--revision", default=None, help="Model commit or tag when --model points to Hugging Face.")
    traces.add_argument("--device", default="cpu")
    traces.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    traces.add_argument("--local-files-only", action="store_true")
    traces.add_argument("--trials", type=int, default=10)
    traces.add_argument("--seed", type=int, default=20260719)
    for command in (scores, matrices):
        command.add_argument("--lexical-scores", type=Path,
                             help="Optional CSV with the same conditions and all three lexical metrics.")
    for command in (scores, matrices, traces):
        command.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.mode == "scores":
        frame = load_csv(args.input)
    elif args.mode == "matrices":
        frame = score_matrices(load_csv(args.manifest), args.matrix_dir)
    else:
        from pairs import score_traces

        frame = score_traces(args, score_distances)
    if getattr(args, "lexical_scores", None):
        lexical = load_csv(args.lexical_scores)
        validate_conditions(lexical)
        frame = frame.drop(columns=LEXICAL, errors="ignore").merge(
            lexical[KEYS + LEXICAL], on=KEYS, how="outer", validate="one_to_one"
        )
    trial_curves, curves, endpoints = summarize(frame)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in (("rows", frame), ("trial_curves", trial_curves),
                        ("curves", curves), ("endpoints", endpoints)):
        table.to_csv(args.output_dir / f"{name}.csv", index=False)
    print(endpoints.to_string(index=False, float_format=lambda value: f"{value:.6g}"))


if __name__ == "__main__":
    main()
