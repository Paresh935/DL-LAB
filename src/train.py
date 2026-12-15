
import joblib

from src.utils import load_config, create_directory
from src.data import load_data, split_data
from src.model import create_model
from src.evaluate import evaluate_model


def main():

    # Load configuration
    config = load_config()

    # Create output directories
    create_directory("models")
    create_directory("results")

    # Load dataset
    X, y = load_data(config)

    print("Dataset loaded successfully!")
    print("Features:", X.columns.tolist())
    print("Dataset shape:", X.shape)

    # Split dataset
    X_train, X_test, y_train, y_test = split_data(
        X, y, config
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Create model
    model = create_model(config)

    # Train model
    model.fit(X_train, y_train)

    print("\nModel training completed!")

    # Save model
    joblib.dump(model, config["paths"]["model"])

    print("Model saved successfully!")

    # Evaluate model
    evaluate_model(
        model, X_test, y_test, config
    )


if __name__ == "__main__":
    main()
