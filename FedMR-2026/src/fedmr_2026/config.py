from types import SimpleNamespace
import os
from pathlib import Path


os.environ["HF_HUB_OFFLINE"] = "1"


os.environ["TRANSFORMERS_OFFLINE"] = "1"


ROOT = Path(__file__).resolve().parents[2]


DATA = Path("/home/WangZP/DaiMa/kdd2026-dataset/dataset_category/Arts_and_Entertainment")#your path


DEFAULT_BASE_URL = "http://219.222.20.79:30259"#your api 


CONFIG = dict(
    dataset=None,
    train_file=DATA/"train/data.jsonl",
    validation_file=DATA/"validation/data.jsonl",
    eval_file=DATA/"test/data.jsonl",
    max_memory_units=100000,
    recent_seconds=86400.,
    continual=False,
    follow=False,
    online_file=None,
    base_url=DEFAULT_BASE_URL,
    model=None,
    fed_backbone=None,
    fed_only=False,
    metrics="fedmr_metrics.jsonl",
    memory_checkpoint=None,
    check_api=False,
    answer_limit=0,
    subset_size=15000,
    fed_devices=4,
    fed_budget=30.0,
    policy_epochs=4,
    feedback_delay=1,
    fusion=0.4,
    fed_terms=None,
    mlpm_backbone=None,
    mlpm_layer=None,
    sample_ms=50.0,
    power_mw=None,
    fed_watts=10.0,
    state_trace=None,

    exchange=None,
    server=False,
    edge_id=None,
    round_timeout=600,
    join_timeout=86400,
)


SEED = 42


K, TEMP, MU, Z = 100, 0.05, 0.4, 10


POST_RETRIES, PROB_TIMEOUT, LOGPROBS = 2, 90., 20


MPNET_DIR = ""


def settings():
    cfg = SimpleNamespace(**CONFIG)
    for key in ("dataset","train_file","validation_file","eval_file","online_file",
                "fed_backbone","metrics","memory_checkpoint","fed_terms","mlpm_backbone",
                "power_mw","state_trace","exchange"):
        value = getattr(cfg, key)
        if value:
            value = (ROOT / Path(value).expanduser()).resolve()
            setattr(cfg, key, str(value) if key.endswith("backbone") else value)
        else:
            setattr(cfg, key, None)
    return cfg


MODES = ("offline", "online-immediate", "online-batch")


ETA_Q = 0.3
