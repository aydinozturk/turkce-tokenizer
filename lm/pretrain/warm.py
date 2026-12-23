"""Start a new run from another run's checkpoint, keeping the AdamW moments."""

import torch
from model import strip_rope


def load_init(path, model, opt, size, sha, n):
    """Load weights and optimizer state; return a small record for the plan."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state.get("size", "405m"), state["sha"], state["N"]) != (size, sha, n):
        raise ValueError("Init checkpoint has a different model, tokenizer or step size")
    model.load_state_dict(strip_rope(state["model"]))
    opt.load_state_dict(state["optimizer"])
    record = {"step": state["step"], "tokens_seen": state["step"] * n}
    if state.get("plan"):
        record["plan"] = state["plan"]
    del state
    return record
