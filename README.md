# IMDb sentiment classification with CI/CD

**Author:** Hanxin Ye (叶含馨)

This course project uses TF-IDF features and a feedforward PyTorch network for binary sentiment classification. The workflow downloads the assigned IMDb top-500 review dataset, trains and evaluates the model, checks inference, and publishes the artifacts to Hugging Face. The held-out evaluation uses a stratified 80/20 split with seed 42. Ratings are excluded from the inputs.

## Run locally

Install the packages in requirements.txt. Download the pinned course CSV linked in data/README.md into data/imdb_top_500.csv, then run:

```sh
python train.py
python predict.py "A warm and genuinely funny film."
```

The model directory receives model.pt, vectorizer.pkl, config.json, and metrics.json. Load the pickle only from a trusted build.

## Deploy

In GitHub, add a Hugging Face token authorized to write the destination model repository as the Actions secret HF_TOKEN. Optionally set the Actions variable HF_REPO_ID to an existing model repository in owner/name form. By default the workflow uses the token owner's namespace and the name imdb-sentiment-nn. A push to main or a manual workflow run on main publishes artifacts automatically. Pull requests train and test without publishing.

The small held-out evaluation does not establish reliability beyond this course dataset.

