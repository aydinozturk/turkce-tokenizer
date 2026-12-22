import json,hashlib,sys
from pathlib import Path
import numpy as np
from orgu import Orgu88V2
from compare import grams,read,NAMES
d=Path('data/blend/pilot')
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
pin=sha(d/'report.json')
assert pin=='19e8b7f74ca94a73616eda86a162f97061c9e573f66a3e9eaeb8a44590612869'
r=json.loads((d/'report.json').read_text())
D=Path('/tmp/orgu-ref')
cp=D/'common.json' if (D/'common.json').is_file() else D/'common-superset.json'
for key in ['models/orgu88-v2.json','models/lemmas.json']: assert sha(Path(key))==r['inputs'][key],key
tok=Orgu88V2();counts={};a=[]
for name in NAMES:
 p=D/(name+'.val')
 assert sha(p)==r['outputs'][p.name],p
 ids=read(p)
 assert len(ids)>=32769 and int(ids.max())<=87998
 a.append(grams(ids));counts[name]=len(ids)
common=json.loads(cp.read_text())
docs=short=0
b=[];sset=set();tiny=set()
for texts in common.values():
 for t in texts:
  ids=tok.encode(t)
  docs+=1
  if len(ids)>=32:b.append(grams(ids))
  else:
   short+=1
   h=0;anchor=None
   for j,tokid in enumerate(ids):
    h=(h*0x9E3779B97F4A7C15+int(tokid)+1)%(1<<64)
    if j==7:anchor=h
   if len(ids)>=8:sset.add((anchor,len(ids),h))
   elif ids:tiny.add(h)
assert len(a)==7 and len(b)>0
a=np.unique(np.concatenate(a)).astype('<u8');b=np.unique(np.concatenate(b)).astype('<u8')
payload=a.tobytes()+b.tobytes()+np.array(sorted(sset),dtype='<u8').tobytes()+np.array(sorted(tiny),dtype='<u8').tobytes()
info=dict(short8=len(sset),tiny_doc=len(tiny),pilot_pin=pin,common_pin=sha(cp),exact=sha(cp)==r['inputs']['lm/cache/common.json'],pilot_tokens=counts,common_docs=docs,common_short=short,common_groups=len(common),pilot_hashes=len(a),common_hashes=len(b),sha256=hashlib.sha256(payload).hexdigest())
print(json.dumps(info),file=sys.stderr)
sys.stdout.buffer.write(json.dumps(info).encode()+b'\n'+payload)
