import json
from pathlib import Path

from src.json_utils import load_json, save_json


class TestJsonUtils:
    def test_save_and_load_dict(self, tmp_path):
        fname = str(tmp_path / "test.json")
        data = {"key": "value", "num": 42}
        save_json(data, fname)
        loaded = load_json(fname)
        assert loaded == data

    def test_save_and_load_list(self, tmp_path):
        fname = str(tmp_path / "test_list.json")
        data = ["a", "b", "c"]
        save_json(data, fname)
        loaded = load_json(fname)
        assert loaded == data

    def test_file_exists(self, tmp_path):
        fname = str(tmp_path / "test.json")
        save_json({"a": 1}, fname)
        assert Path(fname).exists()

    def test_json_format(self, tmp_path):
        fname = str(tmp_path / "test.json")
        save_json({"x": 1}, fname)
        with Path(fname).open(encoding="utf8") as f:
            content = json.load(f)
        assert content == {"x": 1}
