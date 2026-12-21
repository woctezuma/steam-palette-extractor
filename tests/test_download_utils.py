from src.download_utils import get_image_url, write_to_text_file


class TestDownloadUtils:
    def test_get_image_url(self):
        assert get_image_url("123", "header.jpg") == (
            "https://cdn.cloudflare.steamstatic.com/steam/apps/123/header.jpg"
        )

    def test_write_to_text_file(self, tmp_path):
        output_path = tmp_path / "urls.txt"

        write_to_text_file(["123", "456"], str(output_path), "header.jpg")

        assert output_path.read_text(encoding="utf-8") == (
            "https://cdn.cloudflare.steamstatic.com/steam/apps/123/header.jpg\n"
            "https://cdn.cloudflare.steamstatic.com/steam/apps/456/header.jpg\n"
        )
