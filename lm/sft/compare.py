"""Side-by-side answers and held-out loss for exported Örgü models, through the chat template.

    python lm/sft/compare.py BASE_DIR SFT_DIR --data data/instruct/sft --out compare.json

Answers are sampled (temperature 0.7, top-p 0.9, fixed seed) with the KV cache from score.py;
loss is the mean over answer tokens of sft-<limit>-test.jsonl.
"""

import argparse
import json
from pathlib import Path

import torch
from chat import prompt, reply
from dense import batches, read, summed_loss, tensors
from eval_torch import load
from score import EOS, cached

from orgu import Orgu88V2

SYSTEM = "Sen yardımsever bir Türkçe asistansın."
PROMPTS = [
    "Türkiye'nin başkenti neresidir ve neden başkent olarak seçilmiştir?",
    "Fotosentezi bir ortaokul öğrencisine anlatır mısın?",
    "Sabah erken kalkmak için üç pratik öneri ver.",
    "İstanbul hakkında kısa bir şiir yaz.",
    "Bir müşteriye siparişinin gecikeceğini bildiren kibar bir e-posta yaz.",
    "Yapay zekâ ile makine öğrenmesi arasındaki fark nedir?",
    "Aşağıdaki cümleyi daha resmî hale getir: Toplantıya gelemiyorum, kusura bakmayın.",
    "12 elma 4 kişiye eşit paylaştırılırsa her kişiye kaç elma düşer?",
    "Sağlıklı bir kahvaltı için menü öner.",
    "Bir yazılım ekibinde kod incelemesinin faydaları nelerdir?",
    "Kendini kısaca tanıt.",
    "İklim değişikliğinin başlıca nedenlerini sırala.",
    "Bir iş görüşmesinde en çok sorulan üç soru ve iyi cevap önerileri nedir?",
    "Türk kahvesi nasıl yapılır?",
    "Şu metni tek cümleyle özetle: Şirketimiz bu yıl satışlarını yüzde yirmi artırdı, iki yeni şehirde şube açtı ve çalışan sayısını iki katına çıkardı.",
    "Python'da bir listeyi tersine çevirmenin iki yolunu göster.",
    "Kitap okumayı sevmeyen bir çocuğa okumayı nasıl sevdirebiliriz?",
    "Depo stok sayımı neden düzenli yapılmalıdır?",
    "Bir arkadaşıma doğum günü mesajı yazar mısın?",
    "Güneş sistemindeki gezegenleri Güneş'e yakınlık sırasıyla say.",
]


@torch.no_grad()
def sample(model, ids, limit, device, gen, temperature=0.7, top_p=0.9):
    out, cache, x = [], None, torch.tensor([ids], device=device)
    for _ in range(limit):
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            logits, cache = cached(model, x, cache)
        probs = torch.softmax(logits[0].float() / temperature, -1)
        sorted_p, order = probs.sort(descending=True)
        keep = sorted_p.cumsum(0) - sorted_p < top_p
        nxt = int(order[keep][torch.multinomial(sorted_p[keep] / sorted_p[keep].sum(), 1, generator=gen)])
        out.append(nxt)
        if nxt == EOS:
            break
        x = torch.tensor([[nxt]], device=device)
    return out


@torch.no_grad()
def test_loss(model, rows, device, budget=16384):
    total = n = 0.0
    for idx in batches(rows, budget):
        loss, count = summed_loss(model, *tensors(rows, idx, device))
        total, n = total + loss.item(), n + count
    return total / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=2048)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-new", type=int, default=320)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Orgu88V2()
    rows = read(args.data / f"sft-{args.limit}-test.jsonl", args.limit)
    result = {"prompts": PROMPTS, "models": {}}
    for path in args.models:
        model = load(path, device).eval()
        gen = torch.Generator(device).manual_seed(73)
        answers = []
        for p in PROMPTS:
            ids = prompt([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}], [], tok, 2)
            message, finish = reply(sample(model, ids, args.max_new, device, gen), tok)
            answers.append({"answer": message.get("content"), "finish": finish})
        loss = test_loss(model.float(), rows, device)
        result["models"][str(path)] = {"test_loss": loss, "answers": answers}
        print(path, "test loss", round(loss, 4), flush=True)
        del model
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
