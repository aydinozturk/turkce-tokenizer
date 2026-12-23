"""Örgü-88K v2 single-GPU pretraining profiles. No torch dependency."""

import math
import os
from dataclasses import dataclass

V, HEAD_DIM = 88000, 64
N = 131072  # targets per optimizer step, fixed across context lengths


def context():
    """Block length, RoPE base and YaRN factor. Defaults keep the 2048-token runs unchanged."""
    t = int(os.environ.get("ORGU_CONTEXT", 2048))
    theta = float(os.environ.get("ORGU_ROPE_THETA", 10000.0))
    yarn = float(os.environ.get("ORGU_YARN", 0)) or None
    if t not in (2048, 4096, 8192, 16384) or not 1e3 <= theta <= 1e8:
        raise ValueError("ORGU_CONTEXT must be 2048-16384 (power of 2), ORGU_ROPE_THETA 1e3-1e8")
    if yarn is not None and not 1 < yarn <= 32:
        raise ValueError("ORGU_YARN must be a factor in (1, 32]")
    return t, theta, yarn


def rope_scaling(yarn):
    """transformers/vLLM rope_scaling entry for a YaRN factor (original context 2048)."""
    if yarn is None:
        return None
    return {"rope_type": "yarn", "factor": yarn, "original_max_position_embeddings": 2048}


T, ROPE_THETA, YARN = context()
BLOCKS_PER_STEP = N // T


@dataclass(frozen=True)
class Profile:
    width: int
    ff: int
    layers: int
    kv_heads: int
    micro_batch: int
    peak_lr: float

    @property
    def heads(self):
        return self.width // HEAD_DIM

    @property
    def kv_width(self):
        return self.kv_heads * HEAD_DIM

    @property
    def parameters(self):
        per_layer = 2 * (self.width + self.kv_width) + 3 * self.ff + 2
        return self.width * (V + self.layers * per_layer + 1)


PROFILES = {
    "405m": Profile(1280, 3168, 18, 5, 8, 4e-4),
    "1b": Profile(2048, 5632, 20, 8, 4, 3e-4),
    "1.5b": Profile(2048, 6144, 28, 8, 4, 3e-4),
    "3b": Profile(3072, 8192, 27, 12, 2, 2e-4),
}


def selected():
    name = os.environ.get("ORGU_SIZE", "405m")
    if name not in PROFILES:
        raise ValueError(f"ORGU_SIZE must be one of {', '.join(PROFILES)}")
    return name, PROFILES[name]


def training_steps(count, target=None):
    available = (count - 1) // N
    if target is None:
        return available
    if not N <= target <= count:
        raise ValueError(f"TARGET_TOKENS must be between {N} and {count}")
    return min(available, target // N)


def decay_rate(step, steps, start):
    """Continuation schedule: no re-warmup, linear from start to start/steps."""
    if not (1 <= step <= steps and math.isfinite(start) and start > 0):
        raise ValueError("Invalid decay step or start rate")
    return start * (steps - step + 1) / steps


def extra_validation(spec):
    """Parse 'name=path,name=path' into ordered (name, path) pairs."""
    pairs = []
    for item in filter(None, (spec or "").split(",")):
        name, sep, path = item.partition("=")
        if not sep or not name.isidentifier() or not path:
            raise ValueError(f"Invalid ORGU_EXTRA_VAL item: {item!r}")
        if name in dict(pairs):
            raise ValueError(f"Duplicate ORGU_EXTRA_VAL name: {name}")
        pairs.append((name, path))
    return pairs


def learning_rate(step, steps, peak):
    warmup = min(300, max(1, steps // 10))
    progress = max(0.0, (step / steps - 0.35) / 0.65)
    return peak * min(step / warmup, 1.0) * (0.55 + 0.45 * math.cos(math.pi * progress))
