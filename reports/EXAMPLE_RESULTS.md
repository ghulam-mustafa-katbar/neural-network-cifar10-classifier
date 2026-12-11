# Example results (synthetic)

> **Every value on this page is invented for demonstration. No CIFAR-10 training or test evaluation produced these numbers. Do not present them as measured results.**

The sample table below shows how a completed report could be summarized. The sample selects Run 8 using its validation metrics; the sample test score is shown for illustration only.

| Selected run | Best validation loss | Validation accuracy | Example test accuracy |
|---|---:|---:|---:|
| Run 8: two-hidden-layer MLP, dropout `0.3`, AdamW, early stopping | 1.25 | 59% | 57% |

In this fictional example, the larger, regularized network performs better on validation than the baseline. Its illustrative test score is slightly lower, suggesting some generalization gap. These values do not establish that the experiment will produce this outcome when actually run.

## Example per-class test accuracy

The class scores below are also synthetic. `cat` is marked as the hardest example class only to demonstrate how to report that metric.

| Class | Example accuracy |
|---|---:|
| airplane | 63% |
| automobile | 68% |
| bird | 47% |
| cat | 41% |
| deer | 53% |
| dog | 45% |
| frog | 69% |
| horse | 59% |
| ship | 78% |
| truck | 47% |

For genuine results, run the project and use the generated `artifacts/experiment_summary.csv` and printed per-class test metrics instead.
