import torch

from src.weight_utils import (
    adjust_pairwise_distances,
    normalize_weights,
    scale_indices,
    to_weights,
    to_weights_delta,
    to_weights_source,
    to_weights_target,
    to_weights_wrapper,
)


class TestScaleIndices:
    def test_basic_scaling(self):
        indices = torch.tensor([0, 1, 2, 3])
        result = scale_indices(indices, num_elements=4)
        expected = torch.tensor([0.0, 1 / 3, 2 / 3, 1.0])
        assert torch.allclose(result, expected)

    def test_single_element(self):
        indices = torch.tensor([0])
        result = scale_indices(indices, num_elements=2)
        assert result.item() == 0.0


class TestNormalizeWeights:
    def test_normalization(self):
        weights = torch.tensor([1.0, 2.0, 3.0])
        result = normalize_weights(weights)
        assert torch.isclose(result[0], torch.tensor(1.0 / 3.0))
        assert result.shape == (3,)

    def test_zero_weights(self):
        weights = torch.tensor([0.0, 0.0, 0.0])
        result = normalize_weights(weights)
        assert torch.isnan(result).any() or result.sum() == 0


class TestToWeights:
    def test_zero_factor(self):
        indices = torch.tensor([0.0, 0.5, 1.0])
        result = to_weights(indices, factor=0.0)
        assert torch.allclose(result, torch.ones(3))

    def test_positive_factor(self):
        indices = torch.tensor([0.0, 1.0])
        result = to_weights(indices, factor=1.0)
        assert result[0] < result[1]

    def test_negative_factor(self):
        indices = torch.tensor([0.0, 1.0])
        result = to_weights(indices, factor=-1.0)
        assert result[0] > result[1]


class TestToWeightsWrapper:
    def test_wrapper(self):
        indices = torch.tensor([0, 1, 2, 3])
        result = to_weights_wrapper(indices, factor=1.0, num_elements=4)
        assert result.shape == (4,)
        assert result[0] < result[-1]


class TestToWeightsSource:
    def test_source_weights_normalized(self):
        params = {"factor_source": 1.0}
        indices = torch.tensor([0, 1, 2, 3])
        result = to_weights_source(indices, params, num_elements=4)
        assert result.shape == (4,)
        assert result[0] < result[-1]

    def test_source_weights_monotonic(self):
        params = {"factor_source": 2.0}
        indices = torch.tensor([0, 1, 2, 3, 4])
        result = to_weights_source(indices, params, num_elements=5)
        assert (result[1:] >= result[:-1]).all()


class TestToWeightsTarget:
    def test_target_weights(self):
        params = {"factor_target": 1.0}
        indices = torch.tensor([0, 1, 2, 3])
        result = to_weights_target(indices, params, num_elements=4)
        assert result[0] < result[-1]


class TestToWeightsDelta:
    def test_delta_no_threshold(self):
        params = {
            "factor_ramp": 1.0,
            "low_threshold_ramp": None,
            "high_threshold_ramp": None,
        }
        indices_target = torch.tensor([[0, 1, 2]])
        indices_source = torch.tensor([[0], [1], [2]])
        result = to_weights_delta(
            indices_target,
            indices_source,
            params,
            num_elements=3,
        )
        assert result.shape == (3, 3)

    def test_delta_with_low_threshold(self):
        params = {
            "factor_ramp": 1.0,
            "low_threshold_ramp": -0.5,
            "high_threshold_ramp": None,
        }
        indices_target = torch.tensor([[0, 1, 2]])
        indices_source = torch.tensor([[0], [1], [2]])
        result = to_weights_delta(
            indices_target,
            indices_source,
            params,
            num_elements=3,
        )
        assert result.shape == (3, 3)

    def test_delta_with_high_threshold(self):
        params = {
            "factor_ramp": 1.0,
            "low_threshold_ramp": None,
            "high_threshold_ramp": 0.5,
        }
        indices_target = torch.tensor([[0, 1, 2]])
        indices_source = torch.tensor([[0], [1], [2]])
        result = to_weights_delta(
            indices_target,
            indices_source,
            params,
            num_elements=3,
        )
        assert result.shape == (3, 3)


class TestAdjustPairwiseDistances:
    def test_adjust_shape(self):
        params = {
            "factor_ramp": 1.0,
            "low_threshold_ramp": None,
            "high_threshold_ramp": None,
        }
        pairwise = torch.rand(3, 3)
        result = adjust_pairwise_distances(pairwise, params)
        assert result.shape == (3, 3)

    def test_adjust_nonnegative(self):
        params = {
            "factor_ramp": 1.0,
            "low_threshold_ramp": None,
            "high_threshold_ramp": None,
        }
        pairwise = torch.rand(4, 4)
        result = adjust_pairwise_distances(pairwise, params)
        assert (result >= 0).all()
