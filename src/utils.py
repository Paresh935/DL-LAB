
import yaml
from pathlib import Path

def load_config(path="configs/lab1.yaml"):
    with open(path, "r") as file:
        return yaml.safe_load(file)


def create_directory(path):
    Path(path).mkdir(parents=True, exist_ok=True)
