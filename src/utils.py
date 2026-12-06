from pathlib import Path

import torch

from src.constants import (
    APPID_FNAME,
    FILTERED_APP_IDS_FNAME,
    PALETTE_FNAME,
    POPULAR_APPIDS_FNAME,
    SOLUTIONS_FNAME,
)
from src.json_utils import load_json


def get_app_ids(fname: str = APPID_FNAME) -> list[str]:
    """Load app IDs from a JSON file.

    Args:
        fname: Path to the JSON file.

    Returns:
        List of app ID strings.
    """
    return [str(app_id) for app_id in load_json(fname)]


def get_test_fnames(image_folder: str, file_ext: str = ".jpg", verbose=True):
    """Get sorted list of image file paths from a folder.

    Args:
        image_folder: Path to the image folder.
        file_ext: File extension to filter.
        verbose: Whether to print the count.

    Returns:
        Sorted list of file paths.
    """
    test_fnames = sorted(Path(image_folder).glob(f"*/*{file_ext}"))
    if verbose:
        print(f"#images = {len(test_fnames)}")
    return test_fnames


def get_filtered_app_ids(fname: str = FILTERED_APP_IDS_FNAME) -> dict | list[str]:
    """Load filtered app IDs from a JSON file.

    Args:
        fname: Path to the JSON file.

    Returns:
        List of filtered app IDs.
    """
    return load_json(fname)


def get_pre_computed_palettes(fname: str = PALETTE_FNAME) -> torch.tensor:
    """Load pre-computed palettes from a PyTorch file.

    Args:
        fname: Path to the .pth file.

    Returns:
        Tensor of pre-computed palettes.
    """
    return torch.load(fname)


def get_egs_solutions(fname: str = SOLUTIONS_FNAME) -> dict | list[str]:
    """Load EGS solutions from a JSON file.

    Args:
        fname: Path to the JSON file.

    Returns:
        EGS solutions dictionary.
    """
    return load_json(fname)


def get_popular_appids(fname: str = POPULAR_APPIDS_FNAME) -> list[str]:
    """Load popular app IDs from a JSON file.

    Args:
        fname: Path to the JSON file.

    Returns:
        List of popular app ID strings.
    """
    return get_app_ids(fname)
