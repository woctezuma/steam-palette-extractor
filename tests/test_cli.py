import pytest
import torch
from PIL import Image

from src.cli import main, parse_args
from src.constants import COLOR_SPACES, NUM_COLORS
from src.json_utils import save_json


def create_input_files(tmp_path, palettes=None, app_ids=None):
    image_path = tmp_path / "reference.png"
    Image.new("RGB", (8, 8), (255, 0, 0)).save(image_path)

    if palettes is None:
        matching = torch.zeros((NUM_COLORS, 3), dtype=torch.uint8)
        matching[0] = torch.tensor([255, 0, 0], dtype=torch.uint8)
        other = torch.zeros((NUM_COLORS, 3), dtype=torch.uint8)
        other[:] = torch.tensor([0, 0, 255], dtype=torch.uint8)
        palettes = torch.stack((other, matching))

    palette_path = tmp_path / "palettes.pth"
    torch.save(palettes, palette_path)

    if app_ids is None:
        app_ids = ["101", "202"]
    appids_path = tmp_path / "appids.json"
    save_json(app_ids, str(appids_path))

    return image_path, palette_path, appids_path


def get_cli_args(paths, *extra_args):
    image_path, palette_path, appids_path = paths
    return [
        "--image",
        str(image_path),
        "--palette-file",
        str(palette_path),
        "--appids-file",
        str(appids_path),
        *extra_args,
    ]


class TestParseArgs:
    def test_defaults(self):
        args = parse_args(["--image", "reference.png"])

        assert args.color_space == "linear_hsv"
        assert args.palette_distance == "custom_hausdorff_distance"
        assert args.topk == 10
        assert not args.verbose

    @pytest.mark.parametrize("topk", ["0", "-1"])
    def test_rejects_non_positive_topk(self, topk):
        with pytest.raises(SystemExit) as exc_info:
            parse_args(["--image", "reference.png", "--topk", topk])

        assert exc_info.value.code == 2


class TestMainValidation:
    def test_missing_palette_file(self, tmp_path, capsys):
        paths = (
            tmp_path / "reference.png",
            tmp_path / "missing.pth",
            tmp_path / "missing.json",
        )

        result = main(get_cli_args(paths))

        assert result == 1
        assert "Error: Palette file not found:" in capsys.readouterr().err

    def test_missing_appids_file(self, tmp_path, capsys):
        palette_path = tmp_path / "palettes.pth"
        palette_path.touch()
        paths = (
            tmp_path / "reference.png",
            palette_path,
            tmp_path / "missing.json",
        )

        result = main(get_cli_args(paths))

        assert result == 1
        assert "Error: App IDs file not found:" in capsys.readouterr().err

    def test_malformed_palette_file(self, tmp_path, capsys):
        palette_path = tmp_path / "palettes.pth"
        palette_path.write_text("not a torch file", encoding="utf-8")
        appids_path = tmp_path / "appids.json"
        save_json(["101"], str(appids_path))
        paths = (tmp_path / "reference.png", palette_path, appids_path)

        result = main(get_cli_args(paths))

        assert result == 1
        assert "Error: Could not load palette file:" in capsys.readouterr().err

    def test_malformed_appids_file(self, tmp_path, capsys):
        palette_path = tmp_path / "palettes.pth"
        torch.save(torch.zeros((1, NUM_COLORS, 3)), palette_path)
        appids_path = tmp_path / "appids.json"
        appids_path.write_text("not json", encoding="utf-8")
        paths = (tmp_path / "reference.png", palette_path, appids_path)

        result = main(get_cli_args(paths))

        assert result == 1
        assert "Error: Could not load app IDs file:" in capsys.readouterr().err

    def test_appids_must_be_a_list(self, tmp_path, capsys):
        paths = create_input_files(tmp_path, app_ids={"app_id": 101})

        result = main(get_cli_args(paths))

        assert result == 1
        assert (
            "Error: App IDs file must contain a JSON list." in capsys.readouterr().err
        )

    def test_palette_must_be_a_tensor(self, tmp_path, capsys):
        paths = create_input_files(tmp_path, palettes={"palettes": []})

        result = main(get_cli_args(paths))

        assert result == 1
        assert (
            "Error: Palette file must contain a torch.Tensor."
            in capsys.readouterr().err
        )

    @pytest.mark.parametrize(
        "shape",
        [
            (2, NUM_COLORS),
            (2, NUM_COLORS - 1, 3),
            (2, NUM_COLORS, 4),
        ],
    )
    def test_invalid_palette_shape(self, tmp_path, capsys, shape):
        palettes = torch.zeros(shape)
        paths = create_input_files(tmp_path, palettes=palettes)

        result = main(get_cli_args(paths))

        assert result == 1
        assert (
            f"Error: Expected palette tensor with shape (num_palettes, {NUM_COLORS}, 3)."
            in capsys.readouterr().err
        )

    def test_empty_palettes(self, tmp_path, capsys):
        palettes = torch.zeros((0, NUM_COLORS, 3))
        paths = create_input_files(tmp_path, palettes=palettes, app_ids=[])

        result = main(get_cli_args(paths))

        assert result == 1
        assert "Error: Palette file contains no palettes." in capsys.readouterr().err

    def test_mismatched_palettes_and_appids(self, tmp_path, capsys):
        paths = create_input_files(tmp_path, app_ids=["101"])

        result = main(get_cli_args(paths))

        assert result == 1
        assert "Error: Found 2 palettes but 1 app IDs." in capsys.readouterr().err


class TestMain:
    @pytest.mark.parametrize("color_space", COLOR_SPACES)
    def test_end_to_end_with_synthetic_image(
        self,
        tmp_path,
        capsys,
        color_space,
    ):
        paths = create_input_files(tmp_path)

        result = main(
            get_cli_args(
                paths,
                "--color-space",
                color_space,
                "--topk",
                "1",
            ),
        )

        assert result == 0
        output = capsys.readouterr().out
        assert "Top 1 matches" in output
        assert "1) appID: 202 ; distance: 0.0000" in output
        assert "appID: 101" not in output

    def test_verbose_is_forwarded(self, tmp_path, monkeypatch):
        paths = create_input_files(tmp_path)
        verbose_values = []

        from src import image_utils

        original_prepare_image = image_utils.prepare_image

        def spy_prepare_image(path_or_url, params, verbose=True):
            verbose_values.append(verbose)
            return original_prepare_image(path_or_url, params, verbose=False)

        monkeypatch.setattr(image_utils, "prepare_image", spy_prepare_image)

        result = main(get_cli_args(paths, "--verbose", "--color-space", "rgb"))

        assert result == 0
        assert verbose_values == [True]
