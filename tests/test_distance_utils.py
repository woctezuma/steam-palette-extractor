import torch

from src.distance_utils import (
    get_ground_truth_rank,
    get_ground_truth_ranks,
    get_most_similar_app_ids,
)


class TestGetMostSimilarAppIds:
    def test_topk(self):
        distances = torch.tensor([3.0, 1.0, 2.0, 0.5])
        app_ids = ["a", "b", "c", "d"]
        result_ids, result_indices = get_most_similar_app_ids(
            distances,
            app_ids,
            topk=2,
        )
        assert result_ids == ["d", "b"]
        assert result_indices.tolist() == [3, 1]

    def test_no_topk(self):
        distances = torch.tensor([3.0, 1.0, 2.0])
        app_ids = ["a", "b", "c"]
        result_ids, _ = get_most_similar_app_ids(distances, app_ids, topk=0)
        assert result_ids == ["b", "c", "a"]

    def test_topk_larger_than_list(self):
        distances = torch.tensor([2.0, 1.0])
        app_ids = ["a", "b"]
        result_ids, _ = get_most_similar_app_ids(distances, app_ids, topk=10)
        assert len(result_ids) == 2


class TestGetGroundTruthRank:
    def test_found(self):
        rank = get_ground_truth_rank(123, ["456", "123", "789"], verbose=False)
        assert rank == 2

    def test_not_found(self):
        rank = get_ground_truth_rank(999, ["456", "123"], verbose=False)
        assert rank is None

    def test_none_app_id(self):
        rank = get_ground_truth_rank(None, ["456", "123"], verbose=False)
        assert rank is None


class TestGetGroundTruthRanks:
    def test_multiple(self):
        ranks = get_ground_truth_ranks(
            [123, 456, 999],
            ["456", "123", "789"],
            verbose=False,
        )
        assert ranks == [2, 1]

    def test_empty(self):
        ranks = get_ground_truth_ranks([], ["456", "123"], verbose=False)
        assert ranks == []

    def test_all_none(self):
        ranks = get_ground_truth_ranks([None, None], ["456"], verbose=False)
        assert ranks == []

    def test_order_preserved(self):
        ranks = get_ground_truth_ranks([789, 123], ["456", "123", "789"], verbose=False)
        assert ranks == [3, 2]
