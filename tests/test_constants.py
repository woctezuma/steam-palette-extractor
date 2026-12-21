from src.constants import (
    COLOR_SPACES,
    NUM_CHANNELS,
    NUM_COLORS,
    PALETTE_DISTANCES,
    get_default_params,
)


class TestConstants:
    def test_num_colors(self):
        assert NUM_COLORS == 8

    def test_num_channels(self):
        assert NUM_CHANNELS == 3

    def test_color_spaces(self):
        assert "rgb" in COLOR_SPACES
        assert "hsv" in COLOR_SPACES
        assert "linear_hsv" in COLOR_SPACES
        assert "cielab" in COLOR_SPACES
        assert "cieluv" in COLOR_SPACES

    def test_palette_distances(self):
        assert "sum_pairwise_distances" in PALETTE_DISTANCES
        assert "hausdorff_distance" in PALETTE_DISTANCES
        assert "modified_hausdorff_distance" in PALETTE_DISTANCES
        assert "custom_hausdorff_distance" in PALETTE_DISTANCES


class TestGetDefaultParams:
    def test_returns_dict(self):
        params = get_default_params()
        assert isinstance(params, dict)

    def test_required_keys(self):
        params = get_default_params()
        required = [
            "color_space",
            "factor_ramp",
            "factor_source",
            "factor_target",
            "palette_distance",
            "topk",
        ]
        for key in required:
            assert key in params

    def test_default_color_space(self):
        params = get_default_params()
        assert params["color_space"] == "linear_hsv"

    def test_default_palette_distance(self):
        params = get_default_params()
        assert params["palette_distance"] == "custom_hausdorff_distance"
