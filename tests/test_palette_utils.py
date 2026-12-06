import torch

from src.palette_utils import (
    compute_distance_between_palettes,
    compute_min_of_weighted_color_distances,
)


def get_default_params():
    return {
        "color_space": "rgb",
        "factor_ramp": 1.0,
        "factor_source": 1.0,
        "factor_target": 1.0,
        "palette_distance": "custom_hausdorff_distance",
        "low_threshold_ramp": None,
        "high_threshold_ramp": None,
        "apply_ramp_in_color_distance": False,
        "apply_ramp_in_palette_distance": False,
        "apply_target_in_color_distance": False,
        "apply_target_in_palette_distance": False,
        "topk": 0,
    }


class TestComputeMinOfWeightedColorDistances:
    def test_without_target_weights(self):
        params = get_default_params()
        pairwise = torch.rand(3, 4)
        result = compute_min_of_weighted_color_distances(pairwise, params, dim=-1)
        assert result.values.shape == (3,)

    def test_with_target_weights(self):
        params = get_default_params()
        params["apply_target_in_color_distance"] = True
        pairwise = torch.rand(3, 4)
        result = compute_min_of_weighted_color_distances(pairwise, params, dim=-1)
        assert result.values.shape == (3,)


class TestComputeDistanceBetweenPalettes:
    def test_sum_pairwise(self):
        params = get_default_params()
        params["palette_distance"] = "sum_pairwise_distances"
        v = torch.rand(1, 4, 3)
        w = torch.rand(5, 4, 3)
        result = compute_distance_between_palettes(v, w, params)
        assert result.shape == (5,)

    def test_hausdorff(self):
        params = get_default_params()
        params["palette_distance"] = "hausdorff_distance"
        v = torch.rand(1, 4, 3)
        w = torch.rand(3, 4, 3)
        result = compute_distance_between_palettes(v, w, params)
        assert result.shape == (3,)

    def test_modified_hausdorff(self):
        params = get_default_params()
        params["palette_distance"] = "modified_hausdorff_distance"
        v = torch.rand(1, 4, 3)
        w = torch.rand(3, 4, 3)
        result = compute_distance_between_palettes(v, w, params)
        assert result.shape == (3,)

    def test_custom_hausdorff(self):
        params = get_default_params()
        params["palette_distance"] = "custom_hausdorff_distance"
        v = torch.rand(1, 4, 3)
        w = torch.rand(3, 4, 3)
        result = compute_distance_between_palettes(v, w, params)
        assert result.shape == (3,)

    def test_sum_pairwise_nonnegative(self):
        params = get_default_params()
        params["palette_distance"] = "sum_pairwise_distances"
        v = torch.rand(1, 4, 3)
        w = torch.rand(3, 4, 3)
        result = compute_distance_between_palettes(v, w, params)
        assert (result >= 0).all()

    def test_hausdorff_nonnegative(self):
        params = get_default_params()
        params["palette_distance"] = "hausdorff_distance"
        v = torch.rand(1, 4, 3)
        w = torch.rand(3, 4, 3)
        result = compute_distance_between_palettes(v, w, params)
        assert (result >= 0).all()

    def test_modified_hausdorff_nonnegative(self):
        params = get_default_params()
        params["palette_distance"] = "modified_hausdorff_distance"
        v = torch.rand(1, 4, 3)
        w = torch.rand(3, 4, 3)
        result = compute_distance_between_palettes(v, w, params)
        assert (result >= 0).all()
