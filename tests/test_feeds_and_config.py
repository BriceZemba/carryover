import json

from carryover import config
from carryover.feeds import read_jsonl_zst


def _compress(data: bytes) -> bytes:
    try:
        from compression import zstd
    except ImportError:
        import zstandard

        return zstandard.ZstdCompressor().compress(data)
    return zstd.compress(data)


def test_read_jsonl_zst_yields_objects_in_order(tmp_path):
    objects = [{"id": 1}, {"id": 2}, {"id": 3}]
    lines = [json.dumps(objects[0]), "", json.dumps(objects[1]), json.dumps(objects[2])]
    path = tmp_path / "feed.jsonl.zst"
    path.write_bytes(_compress(("\n".join(lines) + "\n").encode("utf-8")))

    assert list(read_jsonl_zst(path)) == objects


def test_setting_prefers_environment_over_dotenv(tmp_path, monkeypatch):
    key = "CARRYOVER_TEST_SETTING"
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    (tmp_path / ".env").write_text(f"{key}=dotenv-value\n", encoding="utf-8")
    monkeypatch.setenv(key, "environment-value")

    assert config._setting(key, tmp_path / "default") == (tmp_path / "environment-value").resolve()


def test_setting_resolves_dotenv_relative_path_from_repo_root(tmp_path, monkeypatch):
    key = "CARRYOVER_TEST_SETTING"
    working_directory = tmp_path / "working-directory"
    working_directory.mkdir()
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.chdir(working_directory)
    monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(f"{key}=relative-data\n", encoding="utf-8")

    assert config._setting(key, tmp_path / "default") == (tmp_path / "relative-data").resolve()


def test_setting_uses_default_when_unset(tmp_path, monkeypatch):
    key = "CARRYOVER_TEST_SETTING"
    default = tmp_path / "default"
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.delenv(key, raising=False)

    assert config._setting(key, default) == default.resolve()