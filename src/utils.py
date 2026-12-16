"""Common utilities: config loading, seeding, json io, logging."""
import json
import os
import random
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def project_path(rel):
    """Resolve a path relative to the project root (absolute paths are kept)."""
    if os.path.isabs(rel):
        return rel
    return os.path.join(PROJECT_ROOT, rel)


def load_config(path=None):
    path = path or os.path.join(PROJECT_ROOT, "configs", "rtx5080_config.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(obj, path):
    path = project_path(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return path


def load_json(path):
    with open(project_path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def to_py(obj):
    """Recursively convert numpy / torch scalars to plain python for json serialisation."""
    if isinstance(obj, dict):
        return {k: to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.item() if obj.numel() == 1 else obj.tolist()
    return obj


class Timer:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t0 = time.time()
        print(f"[{self.name}] start", flush=True)
        return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t0
        print(f"[{self.name}] done in {self.dt:.1f}s", flush=True)


def log(msg):
    print(msg, flush=True)
    sys.stdout.flush()


def peak_mem_gb():
    return torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0.0
