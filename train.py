import argparse
import hashlib
import json
import pickle
import re
from pathlib import Path

import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from network import build_model


def clean(text):
    return re.sub(r"<[^>]+>", " ", text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/imdb_top_500.csv"))
    parser.add_argument("--output", type=Path, default=Path("model"))
    args = parser.parse_args()

    seed = 42
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    data = pd.read_csv(args.data, usecols=["text", "label"]).dropna()
    data["text"] = data["text"].map(clean)
    data = data[data["text"].str.strip().ne("")]
    data = data.drop_duplicates(subset="text")
    if set(data["label"]) != {0, 1}:
        raise ValueError("Expected IMDb polarity labels 0 and 1.")
    x_train, x_test, y_train, y_test = train_test_split(
        data["text"], data["label"], test_size=0.2, random_state=seed,
        stratify=data["label"],
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=6000, min_df=2)
    train = torch.from_numpy(vectorizer.fit_transform(x_train).toarray()).float()
    test = torch.from_numpy(vectorizer.transform(x_test).toarray()).float()
    labels = torch.tensor(y_train.to_numpy(), dtype=torch.long)
    batches = DataLoader(TensorDataset(train, labels), batch_size=32, shuffle=True)
    config = {
        "input_features": train.shape[1], "hidden_features": 64,
        "labels": ["negative", "positive"], "seed": seed, "epochs": 12,
    }
    model = build_model(config["input_features"], config["hidden_features"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(config["epochs"]):
        for features, target in batches:
            optimizer.zero_grad()
            loss_fn(model(features), target).backward()
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        predictions = model(test).argmax(dim=1).numpy()
    metrics = {
        "training_examples": len(train), "held_out_examples": len(test),
        "accuracy": accuracy_score(y_test, predictions),
        "macro_f1": f1_score(y_test, predictions, average="macro"),
        "majority_baseline_accuracy": accuracy_score(
            y_test, [int(y_train.mode().iloc[0])] * len(y_test)
        ),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output / "model.pt")
    with (args.output / "vectorizer.pkl").open("wb") as handle:
        pickle.dump(vectorizer, handle)
    for filename, payload in [("config.json", config), ("metrics.json", metrics)]:
        (args.output / filename).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

