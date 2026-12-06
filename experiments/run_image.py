"""Run the paper's fixed-size Colored-MNIST class-coverage experiment."""

import argparse
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments._metrics import condition_metrics, file_sha256, normalize_cloud, summarize_repeats
from experiments._sampling import balanced_fixed_n_indices


def load_colored_mnist_zip(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the upstream training PNGs in the paper's digit and filename order."""
    from PIL import Image

    with ZipFile(path) as archive:
        files = [
            name for name in map(PurePosixPath, archive.namelist())
            if name.suffix == ".png" and name.parent.name in "0123456789"
            and len(name.parent.name) == 1 and name.parent.parent.name == "training"
        ]
        if not files:
            raise ValueError("Expected training/<digit>/*.png in the Colorized MNIST source ZIP.")
        files.sort(key=lambda name: (int(name.parent.name), name.name))
        images = []
        for name in files:
            with archive.open(name.as_posix()) as stream, Image.open(stream) as image:
                images.append(np.asarray(image.convert("RGB")))
    return np.stack(images), np.array([int(name.parent.name) for name in files])


def extract_embeddings(images, backbone: str, device: str, batch_size: int):
    import torch
    from PIL import Image
    from torchvision import models, transforms

    if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
        raise ValueError("Expected uint8 Colored-MNIST images with shape (n, height, width, 3).")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if backbone == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        size = 224
    else:
        model = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
        size = 299
    model.fc = torch.nn.Identity()
    model = model.eval().to(device)
    transform = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    batches = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = torch.stack([transform(Image.fromarray(image)) for image in images[start:start + batch_size]])
            batches.append(model(batch.to(device)).cpu().numpy())
    return np.concatenate(batches, axis=0)


def run_class_coverage(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    backbone: str,
    sample_size: int = 750,
    repeats: int = 10,
    seed: int = 17,
):
    """Compute the paper's class-count curves from externally supplied features."""
    labels = np.asarray(labels, dtype=int)
    embeddings = np.asarray(embeddings)
    if labels.ndim != 1 or embeddings.ndim != 2 or len(labels) != len(embeddings):
        raise ValueError("Expected matching one-dimensional labels and two-dimensional embeddings.")
    all_classes = sorted(np.unique(labels).tolist())
    if repeats < 1 or len(all_classes) < 2 or sample_size < len(all_classes):
        raise ValueError("Use at least one repeat, at least two classes, and samples >= classes.")

    master = np.random.default_rng(seed)
    rows, indices_by_condition = [], {}
    for repeat in range(repeats):
        child_seed = int(master.integers(0, 2**32 - 1))
        random = np.random.default_rng(child_seed)
        class_order = random.permutation(all_classes).tolist()
        for class_count in range(1, len(all_classes) + 1):
            indices, _ = balanced_fixed_n_indices(labels, class_order[:class_count], sample_size, random)
            points = normalize_cloud(embeddings[indices])
            rows.append({
                "backbone": backbone, "repeat": repeat, "repeat_seed": child_seed,
                "target_class_count": class_count, "actual_n": len(indices),
                "class_order": ",".join(map(str, class_order)),
                **condition_metrics(points, distance="cosine", kernel="cosine"),
            })
            indices_by_condition[f"repeat_{repeat}_k_{class_count}"] = indices
    values = pd.DataFrame(rows)
    summary = summarize_repeats(values, "target_class_count", "repeat")
    summary.insert(0, "backbone", backbone)
    return values, summary, indices_by_condition


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source-zip", type=Path, help="External upstream Colorized MNIST ZIP with training PNGs.")
    inputs.add_argument("--images", type=Path, help="External NPZ with images and labels.")
    inputs.add_argument("--embeddings", type=Path, help="External NPZ with embeddings and labels.")
    parser.add_argument("--backbone", required=True, choices=("resnet18", "inception"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=750)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--skip-magarea", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")

    source = args.source_zip or args.images or args.embeddings
    if args.embeddings is not None:
        with np.load(source, allow_pickle=False) as archive:
            embeddings = archive["embeddings"]
            labels = archive["labels"]
        input_kind = "embeddings"
    else:
        if args.source_zip is not None:
            images, labels = load_colored_mnist_zip(source)
            input_kind = "source_zip"
        else:
            with np.load(source, allow_pickle=False) as archive:
                images, labels = archive["images"], archive["labels"]
            input_kind = "images"
        embeddings = extract_embeddings(images, args.backbone, args.device, args.batch_size)
    import torch

    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        values, summary, indices = run_class_coverage(
            embeddings, labels, backbone=args.backbone, sample_size=args.sample_size,
            repeats=args.repeats, seed=args.seed,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    values.to_csv(args.output / "values.csv", index=False)
    summary.to_csv(args.output / "correlations.csv", index=False)
    np.savez_compressed(args.output / "sample_indices.npz", **indices)
    (args.output / "protocol.json").write_text(json.dumps({
        "input_sha256": file_sha256(source), "input_kind": input_kind,
        "sample_size": args.sample_size, "repeats": args.repeats,
        "seed": args.seed, "backbone": args.backbone,
        "distance": "cosine", "kernel": "cosine",
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
