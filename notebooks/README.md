# Notebook companion

The original Colab exercise is being converted into reusable Python modules in `src/cifar10_classifier/`. Run the full workflow from a notebook cell with:

```python
!pip install -e .
!python -m cifar10_classifier.train --output-dir artifacts
```

This keeps training, validation-based model selection, and held-out test evaluation consistent between local Python and Google Colab. The generated CSV summary and selected checkpoint are written to `artifacts/`.
