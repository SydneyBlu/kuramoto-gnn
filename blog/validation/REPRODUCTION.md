# Matching the released implementation

The layer defaults implement Equation (2) in the blog. Five optional settings target the checked Cora configuration of the authors’ released code:

| Setting | Paper-equation default | Released-code option |
| --- | --- | --- |
| Coupling | Pairwise sum Σⱼ aᵢⱼ sin(xⱼ − xᵢ) | `mean_field=True`: rᵢ ⊙ sin(φᵢ − xᵢ) |
| Attention normalization | Softmax | `normalization="squareplus"` |
| Normalization group | Each target’s incoming edges | `normalize_over="source"`: each source’s outgoing edges |
| Gradient through Ω | Enabled | `detach_omega=True` |
| Initial phases | Unconstrained | `clamp=True` in `KuramotoGNN`: clamp X(0) to [0, π] |

Here rᵢ = |Σⱼ aᵢⱼ exp(ιxⱼ)|, with imaginary unit ι, while φᵢ = Σⱼ aᵢⱼ xⱼ is a weighted sum of the phases themselves (an average only if a node's coefficients sum to one). This makes the released mean-field rule different from the paper’s pairwise sine sum.

Unlike softmax, squareplus normalization is not invariant to a common score shift. Passing `batch` applies the maximum-score shift separately to each graph, keeping its attention coefficients independent of other graphs in the mini-batch. This does not guarantee independent adaptive solver step selection.

The checked configuration also needs query/key weights initialized to `1e-5` and reversed directed edges. Not every released option is implemented: cosine-similarity attention and batch normalization are examples of exclusions.

The [executable recipe](compatibility_recipe.py) combines these settings with initialization, solver tolerances and edge reversal. Configuration matching is distinct from reproducing published benchmark results. The [experiment report](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/EXPERIMENTS.md) identifies each historical revision and protocol, including the separate matched-code and paper-setting comparisons.
