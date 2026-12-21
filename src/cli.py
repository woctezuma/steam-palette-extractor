"""Command-line interface for the Steam Palette Extractor."""

import argparse
import pickle
import sys
from pathlib import Path

from src.constants import (
    COLOR_SPACES,
    NUM_CHANNELS,
    NUM_COLORS,
    PALETTE_DISTANCES,
    get_default_params,
)


def parse_args(args=None):
    """Parse command-line arguments.

    Args:
        args: Optional list of arguments (defaults to sys.argv).

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="Find games with palettes similar to a given image.",
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path or URL to the reference image.",
    )
    parser.add_argument(
        "--palette-file",
        type=str,
        default="steam_palette_8.pth",
        help="Path to pre-computed RGB palettes file.",
    )
    parser.add_argument(
        "--appids-file",
        type=str,
        default="filtered_appids.json",
        help="Path to filtered app IDs JSON file.",
    )
    parser.add_argument(
        "--color-space",
        type=str,
        default="linear_hsv",
        choices=COLOR_SPACES,
        help="Color space for distance computation.",
    )
    parser.add_argument(
        "--palette-distance",
        type=str,
        default="custom_hausdorff_distance",
        choices=PALETTE_DISTANCES,
        help="Palette distance metric.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=10,
        help="Positive number of top matches to display.",
    )
    parser.add_argument(
        "--factor-ramp",
        type=float,
        default=1.0,
        help="Factor for ramp weights (index difference).",
    )
    parser.add_argument(
        "--factor-source",
        type=float,
        default=1.0,
        help="Factor for source palette weights.",
    )
    parser.add_argument(
        "--factor-target",
        type=float,
        default=1.0,
        help="Factor for target palette weights.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed output.",
    )
    parsed = parser.parse_args(args)
    if parsed.topk <= 0:
        parser.error("--topk must be a positive integer")
    return parsed


def validate_inputs(pre_computed_palettes, app_ids) -> str | None:
    """Return an error message if the loaded CLI inputs are invalid."""
    import torch

    if not isinstance(app_ids, list):
        return "App IDs file must contain a JSON list."
    if not isinstance(pre_computed_palettes, torch.Tensor):
        return "Palette file must contain a torch.Tensor."
    if pre_computed_palettes.shape[1:] != (NUM_COLORS, NUM_CHANNELS):
        return (
            f"Expected palette tensor with shape (num_palettes, {NUM_COLORS}, "
            f"{NUM_CHANNELS})."
        )
    if pre_computed_palettes.shape[0] == 0:
        return "Palette file contains no palettes."
    if len(app_ids) != pre_computed_palettes.shape[0]:
        return f"Found {pre_computed_palettes.shape[0]} palettes but {len(app_ids)} app IDs."
    return None


def main(args=None):
    """Run palette matching from the command line.

    Args:
        args: Optional list of arguments.

    Returns:
        Exit code (0 for success).
    """
    parsed = parse_args(args)

    from src.distance_utils import get_most_similar_app_ids
    from src.image_utils import prepare_image, transform_palettes
    from src.palette_utils import compute_distance_between_palettes
    from src.utils import get_filtered_app_ids, get_pre_computed_palettes

    params = get_default_params()
    params["color_space"] = parsed.color_space
    params["palette_distance"] = parsed.palette_distance
    params["factor_ramp"] = parsed.factor_ramp
    params["factor_source"] = parsed.factor_source
    params["factor_target"] = parsed.factor_target
    params["topk"] = parsed.topk

    if not Path(parsed.palette_file).exists():
        print(f"Error: Palette file not found: {parsed.palette_file}", file=sys.stderr)
        return 1
    if not Path(parsed.appids_file).exists():
        print(f"Error: App IDs file not found: {parsed.appids_file}", file=sys.stderr)
        return 1

    print(f"Loading palettes from {parsed.palette_file}...")
    try:
        pre_computed_palettes = get_pre_computed_palettes(parsed.palette_file)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as exc:
        print(f"Error: Could not load palette file: {exc}", file=sys.stderr)
        return 1

    try:
        app_ids = get_filtered_app_ids(parsed.appids_file)
    except (OSError, ValueError) as exc:
        print(f"Error: Could not load app IDs file: {exc}", file=sys.stderr)
        return 1

    validation_error = validate_inputs(pre_computed_palettes, app_ids)
    if validation_error is not None:
        print(f"Error: {validation_error}", file=sys.stderr)
        return 1
    pre_computed_app_ids = [str(app_id) for app_id in app_ids]

    pre_computed_palettes = transform_palettes(pre_computed_palettes, params)

    print(f"Preparing reference image: {parsed.image}")
    reference_colors = prepare_image(parsed.image, params, verbose=parsed.verbose)

    print("Computing distances...")
    distances = compute_distance_between_palettes(
        reference_colors,
        pre_computed_palettes,
        params,
    )

    most_similar_app_ids, indices = get_most_similar_app_ids(
        distances,
        pre_computed_app_ids,
        topk=parsed.topk,
    )

    print(f"\nTop {len(most_similar_app_ids)} matches (palette size = {NUM_COLORS}):")
    for i, app_id in enumerate(most_similar_app_ids):
        distance = distances[indices[i]]
        print(f"  {i + 1}) appID: {app_id} ; distance: {distance:.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
