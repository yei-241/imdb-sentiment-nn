---
language: en
pipeline_tag: text-classification
tags:
- imdb
- sentiment-analysis
- pytorch
---

# IMDb sentiment classifier

A TF-IDF vectorizer feeds a two-layer PyTorch classifier that labels English movie reviews as positive or negative. Train/test splitting is stratified, and the vectorizer is fitted on training reviews only. The course dataset is small and results are specific to a single held-out split. See metrics.json for accuracy, macro F1, baseline accuracy, and the confusion matrix.

Use predict.py from the source repository with these four files in its model directory. The pickle vectorizer should only be loaded from a trusted source.

