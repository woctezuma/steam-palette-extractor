import torch
from PIL import Image

from src.constants import NUM_COLORS, get_default_params
from src.image_utils import prepare_image, transform_palettes


class TestPrepareImage:
    def test_loads_local_image(self, tmp_path):
        image_path = tmp_path / "reference.png"
        Image.new("RGB", (8, 8), (255, 0, 0)).save(image_path)
        params = get_default_params()
        params["color_space"] = "rgb"

        colors = prepare_image(str(image_path), params, verbose=False)

        assert colors.shape == (1, NUM_COLORS, 3)
        assert colors[0, 0].tolist() == [255, 0, 0]


class TestTransformPalettes:
    def test_rgb_preserves_values(self):
        palettes = torch.tensor([[[255, 0, 0], [0, 255, 0]]])
        params = get_default_params()
        params["color_space"] = "rgb"

        transformed = transform_palettes(palettes, params)

        assert torch.equal(transformed, palettes)

    def test_linear_hsv_matches_reference_transformation(self):
        palettes = torch.tensor([[[255, 0, 0], [0, 0, 0]]])
        params = get_default_params()
        params["color_space"] = "linear_hsv"

        transformed = transform_palettes(palettes, params)
        expected = torch.tensor([[[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]]])

        assert torch.allclose(transformed, expected)
        assert transformed.dtype == torch.float32
