### [TMLR] PLDiv: Measuring Dataset Diversity and Semantic Collapse via Persistence Landscapes

## Overview

Persistence landscape-based diversity (PLDiv) is a reference-free, geometry-aware metric derived from topological data analysis. The Vietoris–Rips filtration tracks connected components ($H_0$) and loops ($H_1$). In a fixed homology dimension, PLDiv is the total area under the persistence landscape. Its closed form is one quarter of the sum of squared lifetimes over finite persistence intervals.

![PLDiv conceptual pipeline from a data cloud or distance matrix through Vietoris–Rips filtration, persistence diagrams, and persistence landscapes](assets/pldiv-overview.png)

<!-- *PLDiv conceptual pipeline (Figure 1, top).* -->

For $H_0$, the sparse implementation computes a minimum spanning tree (MST) on a symmetrized $k$-nearest-neighbor graph. To compare datasets of different sizes, choose a common subset size and average PLDiv over repeated subsets sampled uniformly without replacement.

## Installation

```sh
python -m pip install -e .
```

Import `compute_pldiv` and `compute_pldiv_sparse_from_embeddings` from `pldiv`. The Quickstart shows how to compute PLDiv for $H_0$ and $H_1$ from embeddings or a distance matrix and how to use Sparse PLDiv on embeddings. It includes examples for Gaussian separation and PCA reconstruction. [Quickstart notebook](examples/pldiv_quickstart.ipynb)

## Experiment Reproducibility

[Data sources and commands](experiments/README.md)

## Citation

```bibtex
@article{ba_pldiv,
  author = {Ba, Yang and Mancenido, Michelle V. and Pan, Rong},
  title = {{PLDiv}: Measuring Dataset Diversity and Semantic Collapse via Persistence Landscapes},
  journal = {Transactions on Machine Learning Research},
  year = {2026},
  url = {https://openreview.net/forum?id=s2jFzGTfUD}
}
```

## License

The project code is available under the [Apache 2.0 License](LICENSE).
