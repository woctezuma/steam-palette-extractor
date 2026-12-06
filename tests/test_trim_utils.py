from src.trim_utils import trim_popular_appids


class TestTrimPopularAppids:
    def test_trim_to_limit(self):
        appids = ["1", "2", "3", "4", "5"]
        params = {"max_num_popular_app_ids": 3}
        result = trim_popular_appids(appids, params)
        assert result == ["1", "2", "3"]

    def test_no_trim_when_under_limit(self):
        appids = ["1", "2"]
        params = {"max_num_popular_app_ids": 10}
        result = trim_popular_appids(appids, params)
        assert result == ["1", "2"]

    def test_zero_limit(self):
        appids = ["1", "2", "3"]
        params = {"max_num_popular_app_ids": 0}
        result = trim_popular_appids(appids, params)
        assert result == []

    def test_limit_larger_than_list(self):
        appids = ["1", "2"]
        params = {"max_num_popular_app_ids": 100}
        result = trim_popular_appids(appids, params)
        assert len(result) == 2
