
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(config):
    df = pd.read_csv(config["data"]["path"])

    X = df[config["data"]["features"]]
    y = df[config["data"]["target"]]

    return X, y


def split_data(X, y, config):
    return train_test_split(
        X,
        y,
        test_size=config["data"]["test_size"],
        random_state=config["training"]["random_state"]
    )

