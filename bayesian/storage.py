"""Saving and loading results, so that every notebook cell can be rerun cheaply."""

import json
import pickle
from pathlib import Path

import numpy as np


def save(path, obj):
    """Pickle obj to path (folders created) and return it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    return obj


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def cached(path, compute, rerun=False):
    """Load path if it exists (and rerun is False), otherwise compute(), save and return it."""
    path = Path(path)
    if path.exists() and not rerun:
        print(f"loaded {path.name}")
        return load(path)
    return save(path, compute())


def save_json(path, obj):
    """Human-readable copy of numbers (arrays become lists, NaN becomes null)."""
    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple, np.ndarray)):
            return [conv(v) for v in (o.tolist() if isinstance(o, np.ndarray) else o)]
        if isinstance(o, (float, np.floating)):
            return float(o) if np.isfinite(o) else None
        if isinstance(o, (np.integer, np.bool_)):
            return o.item()
        return o
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(conv(obj), indent=1))
