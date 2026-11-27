import argparse
import json
import pickle
from pathlib import Path

import torch

from network import build_model
from train import clean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("review")
    parser.add_argument("--model-dir", type=Path, default=Path("model"))
    args = parser.parse_args()
    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    with (args.model_dir / "vectorizer.pkl").open("rb") as handle:
        vectorizer = pickle.load(handle)  # Use only artifacts from your own trusted workflow.
    model = build_model(config["input_features"], config["hidden_features"])
    model.load_state_dict(torch.load(args.model_dir / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    features = torch.from_numpy(vectorizer.transform([clean(args.review)]).toarray()).float()
    with torch.inference_mode():
        scores = model(features).softmax(dim=1)[0]
    print(json.dumps({
        "sentiment": config["labels"][scores.argmax().item()],
        "scores": dict(zip(config["labels"], scores.tolist())),
    }))


if __name__ == "__main__":
    main()

