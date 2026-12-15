import json,time,random
import numpy as np
import sentencepiece as sp
import tiktoken
from tokenizers import Tokenizer
from orgu import Orgu52
from pathlib import Path

def probes():
    pairs=set()
    for line in open('data/test.conllu'):
        fields=line.split('\t')
        if len(fields)!=10 or not fields[0].isdigit(): continue
        word,lemma=fields[1:3]
        if word.isalpha() and len(lemma)>=3 and word.startswith(lemma) and len(word)>len(lemma):
            pairs.add((' '+word,' '+lemma))
    return sorted(pairs)

def models():
    for name,path in [('BPE','models/bpe.json'),('bonur','data/tr.json')]:
        t=Tokenizer.from_file(path)
        yield name,t.get_vocab_size(),lambda s:t.encode(s,add_special_tokens=False).ids,lambda ids:t.decode(ids,skip_special_tokens=False)
    spm=sp.SentencePieceProcessor(model_file='data/trendyol.model')
    yield 'Trendyol',spm.vocab_size(),spm.encode,spm.decode
    tk=tiktoken.get_encoding('o200k_base')
    yield 'o200k',tk.n_vocab,tk.encode_ordinary,tk.decode
    for morph in (False,True):
        m=Orgu52(morphology=morph)
        yield 'Örgü-52K' if morph else 'Min',len(m.tokens),m.encode,m.decode

def compare(counts):
    rng=np.random.default_rng(42)
    samples={}
    for name,a in counts.items():
        samples[name]={}
        for domain,base in a.items():
            if name=='Örgü-52K': continue
            b=np.array(base)
            e=np.array(counts['Örgü-52K'][domain])
            ix=rng.integers(len(b),size=(2000,len(b)))
            diff=100*(1-e[ix].sum(1)/b[ix].sum(1))
            samples[name][domain]=[round(float(x),3) for x in [100*(1-e.sum()/b.sum()),*np.quantile(diff,[.025,.975])]]
    return samples

if __name__=='__main__':
    tests=json.load(open('data/test.json'))
    pairs=probes()
    counts={}
    stats={}
    for name,size,enc,dec in models():
        counts[name]={}
        hits=0
        for w,root in pairs:
            ids=enc(w)
            hits+=any(dec(ids[:i])==root for i in range(1,len(ids)))
        row=stats[name]=dict(size=size,hits=hits,probes=len(pairs),errors=0)
        for domain,docs in tests.items():
            start=time.perf_counter()
            seq=[enc(s) for s in docs]
            elapsed=time.perf_counter()-start
            row['errors']+=sum(dec(ids)!=s for ids,s in zip(seq,docs))
            nums=counts[name][domain]=list(map(len,seq))
            row[domain]=dict(n=len(nums),tokens=sum(nums),chars_per_token=round(sum(map(len,docs))/sum(nums),3),seconds=round(elapsed,3))
        print(name,row,flush=True)
    for key,obj in [('stats',stats),('counts',counts),('savings',compare(counts))]:
        Path('results/'+key+'.json').write_text(json.dumps(obj,indent=2))
