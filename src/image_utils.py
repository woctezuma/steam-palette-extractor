import mediapy as media
import torch

from src.color_utils import (
    change_hsv_coordinates_vectorized,
    extract_colors,
    to_color_space_sequential,
)
from src.constants import NUM_COLORS
from src.display_utils import show_colors


def requires_color_space_transformation(params):
    """Check if color space transformation is needed.

    Args:
        params: Parameter dictionary.

    Returns:
        True if the color space is not RGB.
    """
    return params["color_space"] != "rgb"


def requires_change_of_coordinates(params):
    """Check if HSV coordinate transformation is needed.

    Args:
        params: Parameter dictionary.

    Returns:
        True if the color space starts with "linear".
    """
    return params["color_space"].startswith("linear")


def transform_palettes(palettes: torch.Tensor, params: dict) -> torch.Tensor:
    """Convert palettes to the color space specified by the parameters.

    Args:
        palettes: Tensor of palettes in RGB format.
        params: Parameter dictionary specifying the color space.

    Returns:
        Tensor of palettes in the requested color space.
    """
    if requires_color_space_transformation(params):
        palettes = to_color_space_sequential(
            palettes,
            output_color_space=params["color_space"],
        )
    if requires_change_of_coordinates(params):
        palettes = change_hsv_coordinates_vectorized(palettes)

    return palettes


def prepare_image(path_or_url: str, params: dict, verbose: bool = True) -> torch.tensor:
    """Load an image and prepare its color palette for comparison.

    Args:
        path_or_url: Path to local image or URL.
        params: Parameter dictionary specifying color space.
        verbose: Whether to display the image and colors.

    Returns:
        Tensor of reference colors in the specified color space.
    """
    dominant_colors = extract_colors(path_or_url, num_colors=NUM_COLORS)
    reference_colors = torch.tensor(dominant_colors).unsqueeze(dim=0)

    reference_colors = transform_palettes(reference_colors, params)

    if verbose:
        media.show_image(media.read_image(path_or_url), width=616)
        show_colors(dominant_colors)

    return reference_colors
