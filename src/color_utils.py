from colorsys import rgb_to_hsv

import mediapy as media
import numpy as np
import skimage as ski
import torch
from PIL import Image
from tqdm import tqdm

# Reference:
# https://stackoverflow.com/questions/3241929/python-find-dominant-most-common-color-in-an-image/61730849#61730849


def get_dominant_colors(
    pil_img: Image,
    palette_size: int = 16,
    num_colors: int = 10,
) -> list[list[int]]:
    """Extract dominant colors from an image using adaptive palette quantization.

    Args:
        pil_img: PIL Image object.
        palette_size: Number of colors in the adaptive palette.
        num_colors: Number of dominant colors to return.

    Returns:
        List of RGB color values.
    """
    img = pil_img.copy()
    img.thumbnail((100, 100))

    paletted = img.convert("P", palette=Image.ADAPTIVE, colors=palette_size)

    palette = paletted.getpalette()
    color_counts = sorted(paletted.getcolors(), reverse=True)

    dominant_colors = []
    for i in range(num_colors):
        try:
            palette_index = color_counts[i][1]
            colors = palette[palette_index * 3 : palette_index * 3 + 3]
        except IndexError:
            colors = [0, 0, 0]

        dominant_colors.append(colors)

    return dominant_colors


def extract_colors(path_or_url: str, num_colors: int = 10) -> list[list[int]]:
    """Extract dominant colors from an image file or URL.

    Args:
        path_or_url: Path to local image or URL.
        num_colors: Number of dominant colors to extract.

    Returns:
        List of RGB color values.
    """
    img = media.read_image(path_or_url)
    pil_img = Image.fromarray(img)
    return get_dominant_colors(pil_img, num_colors=num_colors)


def to_hsv(r: int, g: int, b: int) -> tuple[int, int, int]:
    """Convert RGB values to HSV color space.

    Args:
        r: Red component (0-255).
        g: Green component (0-255).
        b: Blue component (0-255).

    Returns:
        Tuple of (H, S, V) each in range 0-255.
    """
    h, s, v = rgb_to_hsv(r / 255, g / 255, b / 255)
    return int(h * 255), int(s * 255), int(v * 255)


def to_color_space(rgb, output_color_space="rgb"):
    """Convert an RGB color to the specified color space.

    Args:
        rgb: RGB color values.
        output_color_space: Target color space (rgb, hsv, linear_hsv, cielab, cieluv).

    Returns:
        Color in the target color space.
    """
    if output_color_space.endswith("lab"):
        return ski.color.rgb2lab(rgb / 255)
    if output_color_space.endswith("luv"):
        return ski.color.rgb2luv(rgb / 255)
    if output_color_space.endswith("hsv"):
        return to_hsv(*rgb)
    return list(rgb)


def to_color_space_sequential(
    palettes: torch.tensor,
    output_color_space: str = "hsv",
) -> torch.tensor:
    """Convert a batch of palettes to the specified color space.

    Args:
        palettes: Tensor of palettes in RGB.
        output_color_space: Target color space.

    Returns:
        Tensor of palettes in the target color space.
    """
    palette_iterator = tqdm(palettes) if len(palettes) > 1 else palettes

    v_aggregated = None
    for dominant_colors in palette_iterator:
        v = torch.tensor(
            np.array(
                [
                    to_color_space(rgb, output_color_space=output_color_space)
                    for rgb in dominant_colors
                ],
            ),
        ).unsqueeze(dim=0)

        if v_aggregated is None:
            v_aggregated = v
        else:
            v_aggregated = torch.cat((v_aggregated, v), dim=0)

    return v_aggregated


def to_hsv_sequential(
    palettes: torch.tensor,
) -> torch.tensor:
    """Convert a batch of palettes from RGB to HSV.

    Args:
        palettes: Tensor of palettes in RGB.

    Returns:
        Tensor of palettes in HSV.
    """
    return to_color_space_sequential(palettes, output_color_space="hsv")


def change_hsv_coordinates_vectorized(
    palettes: torch.tensor,
) -> torch.tensor:
    """Convert HSV hue/saturation to Cartesian coordinates for proper distance computation.

    Args:
        palettes: Tensor of palettes in HSV.

    Returns:
        Tensor with hue/saturation converted to x/y Cartesian coordinates.
    """
    v = palettes.float() / 255

    hue = v[:, :, 0]
    saturation = v[:, :, 1]

    theta = 2 * torch.pi * hue
    radius = saturation

    x = radius * torch.cos(theta)
    y = radius * torch.sin(theta)

    v[:, :, 0] = x
    v[:, :, 1] = y

    return v


def to_linear_hsv(
    dominant_colors: list[list[int]],
    change_coordinates: bool = True,
) -> torch.tensor:
    """Convert RGB colors to linearized HSV (Cartesian hue/saturation).

    Args:
        dominant_colors: List of RGB colors.
        change_coordinates: Whether to convert to Cartesian coordinates.

    Returns:
        Tensor of colors in linearized HSV space.
    """
    v = to_hsv_sequential(dominant_colors)

    if change_coordinates:
        v = change_hsv_coordinates_vectorized(v)

    return v
