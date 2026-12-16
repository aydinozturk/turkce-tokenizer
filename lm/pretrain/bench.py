import time

from model import T, V, setup, torch

m, opt = setup()
for b in [4, 8]:
    x = torch.randint(V, (b, T + 1), device="cuda")
    for i in range(14):
        if i == 4:
            torch.cuda.synchronize()
            t = time.monotonic()
        if i % 2 == 0:
            opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            l = m(x[:, :-1], x[:, 1:])
        (l / 2).backward()
        if i % 2:
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
            opt.step()
    torch.cuda.synchronize()
    print(
        "batch",
        b,
        "tok/s",
        round(b * T * 10 / (time.monotonic() - t)),
        "GB",
        torch.cuda.max_memory_allocated() / 1e9,
        "loss",
        l.item(),
    )
