
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    classification_report
)


def evaluate_model(model, X_test, y_test, config):

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    cm = confusion_matrix(y_test, y_pred)

    report = classification_report(
        y_test, y_pred, output_dict=True
    )

    print("Accuracy:", accuracy * 100, "%")
    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save metrics
    with open(config["paths"]["metrics"], "w") as f:
        json.dump({
            "accuracy": accuracy,
            "confusion_matrix": cm.tolist(),
            "classification_report": report
        }, f, indent=4)

    # Save confusion matrix
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted Values")
    plt.ylabel("Actual Values")
    plt.title("Confusion Matrix - Gaussian Naive Bayes")
    plt.tight_layout()

    plt.savefig(config["paths"]["confusion_matrix"])
    plt.close()

    # Save predictions
    pd.DataFrame({
        "Actual": y_test,
        "Predicted": y_pred
    }).to_csv(config["paths"]["predictions"], index=False)
