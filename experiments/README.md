# Paper Experiment

Install the experiment dependencies and run the commands from the repository root.

```sh
python -m pip install -e ".[experiments]"
```

## Semantic Diversity in Text Embeddings

Download the ZIP from the **Get Data** section and pass the extracted `data/with_metrics/decTest` directory to `--data`. [Diversity-eval repository](https://github.com/GuyTevet/diversity-eval#get-data)

```sh
python -m experiments.run_text --data /path/to/data/with_metrics/decTest --model sentence-transformers/all-mpnet-base-v2 --output outputs/text-mpnet
```

Repeat for each encoder used in the paper.

## Data Near-Duplicate Collapse Detection

Pass `databricks-dolly-15k.jsonl` to `--data`. [Dolly-15K dataset repository](https://huggingface.co/datasets/databricks/databricks-dolly-15k)

```sh
python -m experiments.run_instruction --data /path/to/databricks-dolly-15k.jsonl --output outputs/instruction
```

## Homogenization in Reasoning Traces

To run the experiment on new inputs, prepare a JSONL file with one pair of correct-answer traces from distinct generators per problem. Each record needs `problem`, `anchor_steps`, `branch_steps`, and `branch_replacements`. Supply one validated paraphrase of the aligned prototype step per alternative step. [ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench)

```sh
python experiments/reasoning/run.py traces --input /path/to/pairs.jsonl --output-dir outputs/reasoning
```

Use `matrices` for precomputed trajectory distances or `scores` for saved metric values.

## Diversity in Image Embeddings

Download the repository as a ZIP and pass it to `--source-zip`. [Colorized MNIST repository](https://github.com/jayaneetha/colorized-MNIST)

```sh
python -m experiments.run_image --source-zip /path/to/colorized-MNIST.zip --backbone resnet18 --output outputs/image-resnet18
python -m experiments.run_image --source-zip /path/to/colorized-MNIST.zip --backbone inception --output outputs/image-inception
```

## Comparing PLDiv Across Sample Sizes

### Gaussian mixtures

```sh
python -m experiments.sample_size --dataset synthetic --output outputs/sample_size.csv
```

### Dolly-15K

Pass the source JSONL to `--dolly-data`. [Dolly-15K dataset repository](https://huggingface.co/datasets/databricks/databricks-dolly-15k)

```sh
python -m experiments.sample_size --dataset dolly --dolly-data /path/to/databricks-dolly-15k.jsonl --output outputs/dolly_sample_size.csv
```

Use `--embeddings` to reuse an NPZ of embeddings in source order.
