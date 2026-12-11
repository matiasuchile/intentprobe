from pathlib import Path

import pytest

from intentprobe import config
from intentprobe.config import load_config, lock_mismatches, write_lock
from intentprobe.extract import cache_dir

CONFIG = Path(__file__).parents[1] / "configs" / "llama32_3b.yaml"


def test_config_pins_what_the_plan_requires():
    cfg = load_config(CONFIG)
    assert cfg["chat_template"]["date_string"] == "26 Jul 2024"
    assert cfg["chat_template"]["system_prompt"] is None
    assert len(cfg["model"]["revision"]) == 40  # full commit hash, not a branch
    assert cfg["model"]["dtype"] == "float16"
    main = {"sanity", "E1", "E2", "E3", "E4", "E5"}
    sensitivity = {"E2_layer14", "E3_layer14", "E4_layer14"}  # S5.3, fixed layer 14
    assert set(cfg["experiments"]) == main | sensitivity
    for name in sensitivity:
        assert cfg["experiments"][name]["layers"] == [14]
        assert cfg["experiments"][name]["probes"] == ["lr"]


def test_cache_dir_keys_model_data_pooling_and_layers():
    path = cache_dir("out", "llama32-3b", "v2", "P1", range(29))
    assert path == Path("out/acts/llama32-3b/prompts-v2/P1/layers-0-28")


def test_lock_roundtrip_and_mismatches(tmp_path, monkeypatch):
    lock = tmp_path / "requirements.lock"
    env = {"python": "3.13.0", **{pkg: "1.0" for pkg in config.LOCKED_PACKAGES}}
    monkeypatch.setattr(config, "environment_info", lambda: env)
    write_lock(lock)
    assert lock_mismatches(lock) == {}
    env["torch"] = "2.0+cu126"
    env["pandas"] = None  # uninstalled
    assert lock_mismatches(lock) == {"torch": ("1.0", "2.0+cu126"), "pandas": ("1.0", None)}
    lock.write_text("numpy==1.0\n")  # an incomplete lock must not pass
    assert "scikit-learn" in lock_mismatches(lock)


def test_lock_refuses_missing_packages(tmp_path, monkeypatch):
    env = {"python": "3.13.0", **{pkg: "1.0" for pkg in config.LOCKED_PACKAGES}, "torch": None}
    monkeypatch.setattr(config, "environment_info", lambda: env)
    with pytest.raises(RuntimeError, match="torch"):
        write_lock(tmp_path / "requirements.lock")
