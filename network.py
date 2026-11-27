from torch import nn


def build_model(input_features, hidden_features):
    return nn.Sequential(
        nn.Linear(input_features, hidden_features),
        nn.ReLU(),
        nn.Dropout(0.25),
        nn.Linear(hidden_features, 2),
    )

