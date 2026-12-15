
from sklearn.naive_bayes import GaussianNB


def create_model(config):
    model = GaussianNB(
        var_smoothing=config["model"]["var_smoothing"]
    )

    return model
