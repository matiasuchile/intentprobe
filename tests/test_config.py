from pathlib import Path

from intentprobe.config import load_config
from intentprobe.extract import cache_dir

CONFIG = Path(__file__).parents[1] / "configs" / "llama32_3b.yaml"


def test_config_pins_what_the_plan_requires():
    cfg = load_config(CONFIG)
    assert cfg["chat_template"]["date_string"] == "26 Jul 2024"
    assert cfg["chat_template"]["system_prompt"] is None
    assert len(cfg["model"]["revision"]) == 40  # full commit hash, not a branch
    assert cfg["model"]["dtype"] == "float16"
    assert set(cfg["experiments"]) == {"sanity", "E1", "E2", "E3", "E4", "E5"}


def test_cache_dir_keys_model_data_pooling_and_layers():
    path = cache_dir("out", "llama32-3b", "v2", "P1", range(29))
    assert path == Path("out/acts/llama32-3b/prompts-v2/P1/layers-0-28")
