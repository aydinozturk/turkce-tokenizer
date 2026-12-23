"""Check causal shift, loss, gradients and the exact tied parameter count."""

import torch
import torch.nn.functional as F
from model import setup
from profiles import V, selected

model, _ = setup()
assert sum(p.numel() for p in model.parameters()) == selected()[1].parameters
ids = torch.randint(V, (2, 33), device="cuda")
with torch.autocast("cuda", torch.bfloat16):
    loss = model(ids[:, :-1], ids[:, 1:])
    with torch.no_grad():
        expected = torch.stack(
            [
                F.cross_entropy(model(ids[:, :i]).float(), ids[:, i])
                for i in range(1, 33)
            ]
        ).mean()
torch.testing.assert_close(loss.float(), expected, atol=0.04, rtol=0)
loss.backward()
assert all(
    p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
)
print("causal loss, reference", loss.item(), expected.item(), "gradients OK")
