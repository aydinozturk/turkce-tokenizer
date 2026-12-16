"""Free generation on exactly the same country prompts as the paired choices."""

import json

from local import Orgu88V2, complete, default_model, load
from tr_pairs import pairs

w, meta = load(default_model)
tok = Orgu88V2()
out = []
for tag, p, q, a, b in pairs():
    if tag != "Başkent":
        continue
    for prompt, expected in ((p, a), (q, b)):
        text = complete(w, tok, prompt, 8, 0)[len(prompt) :].strip()
        answer = expected.strip(" .")
        ok = (
            text.startswith(answer)
            and not text[len(answer) : len(answer) + 1].isalpha()
        )
        out.append(
            {"prompt": prompt, "expected": answer, "generated": text, "correct": ok}
        )
        print(prompt, text[:30], ok)
print(sum(v["correct"] for v in out))
(default_model.parent / "tr-capitals.json").write_text(
    json.dumps({"meta": meta, "results": out}, ensure_ascii=False, indent=2)
)
