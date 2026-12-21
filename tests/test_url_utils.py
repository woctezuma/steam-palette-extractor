import pytest

from src.url_utils import (
    from_gift_to_egs_url,
    from_gift_to_steam_url,
    to_egs_url,
    to_steam_url,
)


@pytest.fixture
def solutions():
    return {
        "image": {
            "steam": {
                "url": "https://steam.example/apps/",
                "suffix": "/capsule.jpg",
            },
            "egs": {
                "url": "https://egs.example/gifts/",
                "keyword": ["-small", "-large"],
                "resolution": "/1920x1080/",
            },
        },
    }


class TestUrlUtils:
    def test_to_steam_url(self, solutions):
        assert to_steam_url(solutions, "123") == (
            "https://steam.example/apps/123/capsule.jpg"
        )

    @pytest.mark.parametrize(
        ("index", "keyword"),
        [(1, "-small"), (2, "-large")],
    )
    def test_to_egs_url(self, solutions, index, keyword):
        assert to_egs_url(solutions, index, "abc123") == (
            f"https://egs.example/gifts/{index}{keyword}/1920x1080/abc123"
        )

    def test_from_gift_to_steam_url(self, solutions):
        gift = {"appids": [123, 456]}

        assert from_gift_to_steam_url(solutions, gift, app_id_index=1) == (
            "https://steam.example/apps/456/capsule.jpg"
        )

    def test_from_gift_to_egs_url(self, solutions):
        gift = {"index": 2, "md5": "abc123"}

        assert from_gift_to_egs_url(solutions, gift) == (
            "https://egs.example/gifts/2-large/1920x1080/abc123"
        )
