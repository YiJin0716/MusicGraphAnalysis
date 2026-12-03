# Full MTG-Jamendo SNE graph degree-tail analysis

This directory contains four sparse graphs on the same 55,607 MTG-Jamendo tracks from the 2026-12-02 extended-feature run. The run used 148 acoustic features, 64 PCA dimensions, and SNE perplexity 30.

| File | Edge selection | Undirected edges | Use |
| --- | --- | ---: | --- |
| `graphs/k005.npz` | Top 5 by symmetric SNE affinity | 184,844 | Sensitivity to k and paired edge-selection comparison |
| `graphs/k006.npz` | Top 6 by symmetric SNE affinity | 221,025 | Primary analysis on the first fully connected graph |
| `graphs/k007.npz` | Top 7 by symmetric SNE affinity | 256,983 | Sensitivity to k |
| `matrices/sne_fixed_edges_k005.npz` | Top 5 by Euclidean distance in the same PCA space | 236,259 | Paired edge-selection comparison against `graphs/k005.npz` |

All four use the undirected union of the directed selections and store SNE affinities as edge weights. The two k=5 graphs have the same node order and use the same SNE edge-weighting formula, so their unweighted degree comparison isolates the choice of edge selection at k=5. Both k=5 graphs have six nodes outside their largest connected component. Use all 55,607 nodes in each graph for the comparisons.

`degree_k6_histogram.csv` records exact integer degree counts. Its columns are `k`, `degree`, `node_count`, and `fraction`. For k=6 the counts sum to 55,607 and the observed degree range is 6–48.

## Recompute degrees

Run from this directory with Python, NumPy, and SciPy. Replace the path to load any of the four graphs.

```python
import numpy as np
from scipy.sparse import load_npz

adjacency = load_npz("graphs/k006.npz").tocsr()
degrees = np.diff(adjacency.indptr)
counts = np.bincount(degrees)
```

Degree here is the number of neighbors. The sparse graph files contain the selected edges needed for the analysis.

## Analysis handoff

1. Fit the discrete power-law tail on the k=6 degree sequence and report the fitted lower cutoff, exponent, tail size and fraction, and bootstrap goodness-of-fit p-value.
2. Plot the empirical and fitted complementary cumulative distribution functions. Compare discrete power law, lognormal, and exponential distributions on the same fitted tail.
3. Repeat with SNE k=5 and k=7 for sensitivity, then compare the two k=5 edge-selection rules. Record fitting settings and the random seed. In the interpretation, state that degrees within a graph are dependent and that the usual sample-level bootstrap assumes independence.

Method reference: [Clauset, Shalizi, and Newman (2009)](https://doi.org/10.1137/070710111).

Dataset: [MTG-Jamendo Dataset](https://github.com/MTG/mtg-jamendo-dataset), Bogdanov, Won, Tovstogan, Porter, and Serra (2019), *The MTG-Jamendo Dataset for Automatic Music Tagging*.
