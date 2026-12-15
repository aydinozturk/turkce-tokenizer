"""Örgü-52K, Örgü-88K v1 and v2. Only v1 uses the Bilge vocabulary.
Örgü-88K v1 Bilge ile geliştirilmiştir — https://bilge.gov.tr/license
Encode plain text only. Control IDs are supplied by the caller."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import ahocorasick
from tokenizers import Tokenizer

SUFFIXES = frozenset("""lar ler ları leri lardan lerden ların lerin dan den tan ten da de ta te la le lık lik luk lük lı li lu lü cı ci cu cü sız siz suz süz mız miz muz müz ımız imiz umuz ümüz ın in un ün nın nin nun nün ya ye yı yi yu yü sı si su sü mak mek yor ıyor iyor uyor üyor dı di du dü tı ti tu tü mış miş muş müş acak ecek dır dir dur dür ma me ken ca ce""".split())


class Orgu52:
    def __init__(self, path=Path(__file__).parent/'models/bpe.json', morphology=True):
        base=Tokenizer.from_file(str(path))
        self.pre=base.pre_tokenizer
        self.decoder=base.decoder
        self.tokens=[base.id_to_token(i) for i in range(base.get_vocab_size())]
        self.bos,self.eos,self.pad=range(len(self.tokens),len(self.tokens)+3)
        self.vocab_size=self.pad+1
        self._build_index(Path(path).with_name("lemmas.json"), morphology)

    def _build_index(self, lemma_path, morphology, excluded=()):
        suffixes=SUFFIXES
        lemmas=set(json.loads(lemma_path.read_text())) if morphology else set()
        self.index=ahocorasick.Automaton()
        for i,t in enumerate(self.tokens):
            if i in excluded:
                continue
            s=self.decoder.decode([t])
            cost=100*('�' in s) - 10*(morphology and s in suffixes)
            self.index.add_word(t,(len(t),i,cost,s.lstrip() in lemmas))
        self.index.make_automaton()
        self.split=lru_cache(maxsize=65536)(self._split)

    def _split(self,word):
        # Aho-Corasick emits all vocabulary matches in end-position order.
        best=[(0,0,0,0)]+[(len(word)+1,)]*len(word)
        for last,(size,idx,penalty,root) in self.index.iter(word):
            end=last+1
            start=end-size
            n,c=best[start][:2]
            candidate=(n+1,c+penalty-20*(root and start==0),idx,start)
            if candidate<best[end]:
                best[end]=candidate
        out=[]
        pos=len(word)
        while pos:
            _,_,idx,pos=best[pos]
            out.append(idx)
        return tuple(reversed(out))

    def encode(self,text):
        return [i for w,_ in self.pre.pre_tokenize_str(text) for i in self.split(w)]

    def decode(self,ids):
        parts=[]
        for i in ids:
            if not 0<=i<len(self.tokens):
                raise ValueError(f'Control or invalid ID: {i}')
            parts.append(self.tokens[i])
        return self.decoder.decode(parts)


REV = "80a1afcddd45b33cebad7924d3233316d33dde88"
FILE = Path(__file__).resolve().parent / "data/bilge/tokenizer.json"
SHA = "a4dec2a3a50d29eadfda1e2a9ccf2d346dc91064045b0658662e97b4cd106ef1"


def load_base():
    if not FILE.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download("BILGEM-AI/Bilge-9B-base", FILE.name,
                        revision=REV, local_dir=FILE.parent)
    assert hashlib.sha256(FILE.read_bytes()).hexdigest() == SHA
    base = Tokenizer.from_file(str(FILE))
    # Interpret literal control strings as plain text for both methods.
    base.encode_special_tokens = True
    return base


class OrguBilge(Orgu52):
    """For the pinned Bilge tokenizer only. Never emit controls from plain text."""

    def __init__(self, base, morphology=True, *, size=144000, expanded=False):
        self.pre = base.pre_tokenizer
        self.decoder = base.decoder
        if size == 144000:
            ids = range(size)
        elif 64000 <= size < 144000:
            tag = "_expanded" if expanded else ""
            path = FILE.parent / f"ek{size}{tag}.json"
            if path.exists():
                ids = json.loads(path.read_text())
            else:
                removed = json.loads((FILE.parent / f"removed{tag}.json").read_text())
                ids = sorted(set(range(144000)) - set(removed[:144000-size]))
            assert ids == sorted(set(ids)) and len(ids) == size
            assert ids[:256] == list(range(256))
        else:
            raise ValueError(size)
        self.vocab_size = size
        self.tokens = [base.id_to_token(i) for i in ids]
        assert len([t for t in self.tokens if len(t) == 1]) == 256
        self.controls = set(base.get_added_tokens_decoder())
        assert self.controls == set(range(256))
        self.bos, self.eos, self.pad = range(3)
        self._build_index(Path(__file__).resolve().parent / "models/lemmas.json", morphology, self.controls)

    def decode(self, ids):
        ids = list(ids)
        if self.controls.intersection(ids):
            raise ValueError("Control ID in plain text")
        return super().decode(ids)



class Orgu88(OrguBilge):
    """Örgü-88K with the expanded selection used for the language models."""

    def __init__(self):
        if not any((FILE.parent / name).is_file() for name in
                   ("ek88000_expanded.json", "removed_expanded.json")):
            raise FileNotFoundError("Örgü-88K için önce python prune_bilge.py --expanded çalıştırın.")
        super().__init__(load_base(), size=88000, expanded=True)


class Orgu88V2:
    """Independent byte vocabulary. Find a shortest segmentation across each text."""

    def __init__(self, path=Path(__file__).resolve().parent / "models/orgu88-v2.json",
                 morphology=True):
        model = json.loads(Path(path).read_text())
        self.tokens = [bytes.fromhex(piece) for piece in model["pieces"]]
        self.bos, self.eos, self.pad = (model[k] for k in ("bos", "eos", "pad"))
        self.vocab_size = len(self.tokens) + 3
        if (model["format"] != "orgu-hex-v1" or self.vocab_size != 88000
                or (self.bos, self.eos, self.pad) != (87997, 87998, 87999)
                or len(set(self.tokens)) != 87997 or b"" in self.tokens
                or self.tokens[:256] != [bytes([k]) for k in range(256)]):
            raise ValueError("Invalid Örgü-88K v2 vocabulary")
        lemma_path = Path(__file__).resolve().parent / "models/lemmas.json"
        lemmas = set(json.loads(lemma_path.read_text())) if morphology else set()
        self.index = ahocorasick.Automaton()
        for idx, token in enumerate(self.tokens):
            part = token.decode("utf-8", "replace")
            penalty = 100 * ("�" in part) - 10 * (morphology and part in SUFFIXES)
            root = part.lstrip() in lemmas
            # Latin-1 is a reversible one-character view of each byte for pyahocorasick.
            self.index.add_word(token.decode("latin1"), (len(token), idx, penalty, root))
        self.index.make_automaton()

    def encode(self, text):
        data = text.encode("utf-8")
        best = [(0, 0, 0, 0)] + [(len(data)+1,)] * len(data)
        for last, (length, idx, penalty, root) in self.index.iter(data.decode("latin1")):
            end = last+1
            start = end-length
            n, cost = best[start][:2]
            if root and (not start or data[start] == 32 or data[start-1] <= 32):
                penalty -= 20
            candidate = (n+1, cost+penalty, idx, start)
            if candidate < best[end]:
                best[end] = candidate
        ids = []
        end = len(data)
        while end:
            _, _, idx, end = best[end]
            ids.append(idx)
        ids.reverse()
        return ids

    def decode(self, ids):
        parts = []
        for idx in ids:
            if not 0 <= idx < self.bos:
                raise ValueError(f"Control or invalid ID: {idx}")
            parts.append(self.tokens[idx])
        return b"".join(parts).decode("utf-8", "replace")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Örgü Türkçe tokenizer")
    parser.add_argument("--size", choices=["52", "88", "88-v2"], default="52")
    parser.add_argument("text", nargs="*")
    args = parser.parse_args()
    model = {"52": Orgu52, "88": Orgu88, "88-v2": Orgu88V2}[args.size]()
    label = "Örgü-88K v2" if args.size == "88-v2" else f"Örgü-{args.size}K"
    for text in args.text or ["İstanbul'daki öğrencilerimizden haber var mı?"]:
        ids = model.encode(text)
        print(label, ids, [model.decode([i]) for i in ids])
        assert model.decode(ids) == text


if __name__ == "__main__":
    main()
