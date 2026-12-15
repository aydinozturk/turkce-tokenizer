import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from evaluate import measure, restore

for run in sys.argv[1:]:
    model, t, cfg = restore(run)
    assert model.size() == cfg["params"]
    text = "Öğrencilerimiz yarın İzmir’e doğru yola çıkacak."
    ids = t.enc(text)
    assert t.dec(ids) == text
    a = mx.array([[t.bos, *ids]])
    logits = model(a)
    # Causal invariance and reference NLL
    b = mx.array([[t.bos, *ids[:4], 12, 55, 63, *ids[7:]]])
    assert mx.allclose(logits[:, :5], model(b)[:, :5]).item()
    assert mx.allclose(logits[:, -1:], model(a, last=True), atol=0.25).item()
    ref = -sum(
        nn.log_softmax(logits[0, i].astype(mx.float32))[idx].item()
        for i, idx in enumerate(ids)
    ) / np.log(2)
    actual = measure(model, t, [(0, ids)], cfg["ctx"])[0]
    assert abs(ref - actual) < 0.01, (ref, actual)
    print(run, "OK", model.size(), len(ids), actual)
