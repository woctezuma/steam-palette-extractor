import torch

from src.score_utils import to_score


class TestToScore:
    def test_score_shape_2d(self):
        params = {
            "factor_source": 1.0,
            "factor_target": 1.0,
            "factor_ramp": 1.0,
            "low_threshold_ramp": None,
            "high_threshold_ramp": None,
            "apply_target_in_palette_distance": True,
            "apply_ramp_in_palette_distance": True,
        }
        minimal_distances = torch.rand(2, 3)
        indices = torch.randint(0, 3, (2, 3))
        result = to_score(minimal_distances, indices, params)
        assert result.shape == (2,)

    def test_score_2d_no_optional_weights(self):
        params = {
            "factor_source": 1.0,
            "factor_target": 1.0,
            "factor_ramp": 1.0,
            "low_threshold_ramp": None,
            "high_threshold_ramp": None,
            "apply_target_in_palette_distance": False,
            "apply_ramp_in_palette_distance": False,
        }
        minimal_distances = torch.rand(2, 3)
        indices = torch.randint(0, 3, (2, 3))
        result = to_score(minimal_distances, indices, params)
        assert result.shape == (2,)
        assert (result >= 0).all()

    def test_score_nonnegative(self):
        params = {
            "factor_source": 1.0,
            "factor_target": 1.0,
            "factor_ramp": 1.0,
            "low_threshold_ramp": None,
            "high_threshold_ramp": None,
            "apply_target_in_palette_distance": True,
            "apply_ramp_in_palette_distance": True,
        }
        minimal_distances = torch.rand(4, 4)
        indices = torch.randint(0, 4, (4, 4))
        result = to_score(minimal_distances, indices, params)
        assert (result >= 0).all()
