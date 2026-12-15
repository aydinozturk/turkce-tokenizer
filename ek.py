"""Ek-52K. Encode plain text only. Control IDs are supplied by the caller."""
from functools import lru_cache
from pathlib import Path
import ahocorasick,json
from tokenizers import Tokenizer

class Ek:
    def __init__(self, path=Path(__file__).parent/'models/bpe.json', morphology=True):
        base=Tokenizer.from_file(str(path))
        self.pre=base.pre_tokenizer
        self.decoder=base.decoder
        self.tokens=[base.id_to_token(i) for i in range(base.get_vocab_size())]
        self.bos,self.eos,self.pad=range(len(self.tokens),len(self.tokens)+3)
        self.vocab_size=self.pad+1
        suffixes=set("""lar ler ları leri lardan lerden ların lerin dan den tan ten da de ta te la le lık lik luk lük lı li lu lü cı ci cu cü sız siz suz süz mız miz muz müz ımız imiz umuz ümüz ın in un ün nın nin nun nün ya ye yı yi yu yü sı si su sü mak mek yor ıyor iyor uyor üyor dı di du dü tı ti tu tü mış miş muş müş acak ecek dır dir dur dür ma me ken ca ce""".split())
        lemmas=set(json.loads(Path(path).with_name("lemmas.json").read_text())) if morphology else set()
        self.index=ahocorasick.Automaton()
        for i,t in enumerate(self.tokens):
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

if __name__=='__main__':
    import sys
    model=Ek()
    for x in sys.argv[1:] or ["İstanbul'daki öğrencilerimizden haber var mı?"]:
        ids=model.encode(x)
        print(ids,[model.decode([i]) for i in ids])
        assert model.decode(ids)==x
