import torch

from src.json_utils import save_json
from src.utils import (
    get_app_ids,
    get_filtered_app_ids,
    get_pre_computed_palettes,
    get_test_fnames,
)


class TestUtils:
    def test_app_id_json_round_trip(self, tmp_path):
        appids_path = tmp_path / "appids.json"
        filtered_path = tmp_path / "filtered.json"
        save_json([101, "202"], str(appids_path))
        save_json(["202"], str(filtered_path))

        assert get_app_ids(str(appids_path)) == ["101", "202"]
        assert get_filtered_app_ids(str(filtered_path)) == ["202"]

    def test_palette_tensor_round_trip(self, tmp_path):
        palette_path = tmp_path / "palettes.pth"
        palettes = torch.arange(24).reshape((2, 4, 3))
        torch.save(palettes, palette_path)

        loaded = get_pre_computed_palettes(str(palette_path))

        assert torch.equal(loaded, palettes)

    def test_get_test_fnames_filters_and_sorts(self, tmp_path):
        first_folder = tmp_path / "1"
        second_folder = tmp_path / "2"
        first_folder.mkdir()
        second_folder.mkdir()
        second_image = second_folder / "202.jpg"
        first_image = first_folder / "101.jpg"
        ignored_image = first_folder / "ignored.png"
        second_image.touch()
        first_image.touch()
        ignored_image.touch()

        filenames = get_test_fnames(str(tmp_path), verbose=False)

        assert filenames == sorted([first_image, second_image])
