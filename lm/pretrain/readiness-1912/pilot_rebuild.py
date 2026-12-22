from producer import *
from compare import PILOT
from pathlib import Path
from collections import Counter
import build,fetch
from build import RICH,collect,mix,validation as validate_pilot
from compare import grams
import numpy as np, json,tempfile
import hashlib
D=Path('/tmp/orgu-ref')
tmp=D
enc=Encoder(tmp)
token_bytes=enc.tok.tokens
samples={};it=iter(validation())
for group in REVISIONS:
 texts=set()
 for _ in src[group]['files']:
  v=next(it)
  for a,b in zip(np.flatnonzero(v==87997),np.flatnonzero(v==87998),strict=True):
   texts.add(b''.join(map(token_bytes.__getitem__,v[a+1:min(a+6001,b)].tolist())).decode('utf8','ignore')[:1500])
 require(len(texts)>=1000,group)
 samples[group]=sorted(texts,key=lambda t:hashlib.sha256(t.encode()).digest())[:1000]
(D/'holdout.json').write_text(json.dumps(samples,ensure_ascii=False))
report=read(PILOT/'report.json')
require(checksum(D/'holdout.json')==report['inputs']['data/orgu-v2/work/holdout.json'],'holdout')
build.EXCLUSIONS=[exclude,D/('common.json' if (D/'common.json').is_file() else 'common-superset.json'),D/'holdout.json']
scan=build.make_filter(tmp)
def locate(name):return D/(name+'.jsonl' if name in fetch.BILGE else name)
build.location=locate
dedup=Dedup()
pools,valid,sources={},{},{}
for name in RICH:
 require(checksum(locate(name))==fetch.SHA256[name],name)
 sources[name]=Counter()
 pools[name],valid[name]=collect(name,enc,scan,dedup,sources[name])
control,enriched=mix(pools,enc.tok.bos)
hashes=np.sort(np.concatenate([grams(control),grams(enriched)]))
for name,docs in valid.items():
 p=D/(name+'.val')
 validate_pilot(docs,hashes,sources[name]).tofile(p)
 print(name,checksum(p)==report['outputs'][p.name],flush=True)
for name in valid:
 p=D/(name+'.val')
 require(checksum(p)==report['outputs'][p.name],name)
print('PUBLIC_PILOT_OK',flush=True)
