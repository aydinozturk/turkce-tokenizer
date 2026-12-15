"""Örgü-52K and Örgü-88K. Bilge ile geliştirilmiştir — https://bilge.gov.tr/license
 Encode plain text only. Control IDs are supplied by the caller."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import ahocorasick
from tokenizers import Tokenizer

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
        suffixes=set("""lar ler ları leri lardan lerden ların lerin dan den tan ten da de ta te la le lık lik luk lük lı li lu lü cı ci cu cü sız siz suz süz mız miz muz müz ımız imiz umuz ümüz ın in un ün nın nin nun nün ya ye yı yi yu yü sı si su sü mak mek yor ıyor iyor uyor üyor dı di du dü tı ti tu tü mış miş muş müş acak ecek dır dir dur dür ma me ken ca ce""".split())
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


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Örgü Türkçe tokenizer")
    parser.add_argument("--size", choices=[52, 88], default=52, type=int)
    parser.add_argument("text", nargs="*")
    args = parser.parse_args()
    model = Orgu88() if args.size == 88 else Orgu52()
    for text in args.text or ["İstanbul'daki öğrencilerimizden haber var mı?"]:
        ids = model.encode(text)
        print(f"Örgü-{args.size}K", ids, [model.decode([i]) for i in ids])
        assert model.decode(ids) == text


if __name__ == "__main__":
    main()
