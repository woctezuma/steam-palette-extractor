import json
from pathlib import Path


def load_json(fname: str) -> dict | list[str]:
    """Load data from a JSON file.

    Args:
        fname: Path to the JSON file.

    Returns:
        Parsed JSON data as dict or list.
    """
    with Path(fname).open(encoding="utf8") as f:
        return json.load(f)


def save_json(data: dict | list, fname: str) -> None:
    """Save data to a JSON file.

    Args:
        data: Data to save (dict or list).
        fname: Path to the output JSON file.
    """
    with Path(fname).open("w", encoding="utf8") as f:
        json.dump(data, f)
