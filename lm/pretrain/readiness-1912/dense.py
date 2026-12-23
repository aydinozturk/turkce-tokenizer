from pathlib import Path
import os,sys,hashlib,ctypes,json,time,subprocess,tempfile
from collections import Counter
import numpy as np
from multiprocessing import get_context
from mix import load_mix,checksum,require,TOKENIZER,dataset_path,runtime_digest
from profiles import PROFILES,N,T,training_steps
from producer import validation,ROOT,base,meta,pin,pilot,src,LOCK,Encoder,pairs,Guard,read,log,save
from compare import PILOT
import make_mix
from download import REVISIONS
start=time.monotonic()
web=base/'web-1b-v1-1912ks'
prior=web/'web-clean-preview'
wpin='b9b2c4d1363753e84c096619687e1c306f8ed00167321e6c1e4bde32e6393c44'
roots={'bilge':base/'data/orgu-v2/work','web':ROOT/'data/blend/web-v1','extra':ROOT/'data/blend/web-extra-v1'}
require(checksum(prior/'mix.json')==wpin==read(web/'final.json')['mix_sha256'],'web')
wm=read(prior/'mix.json')
require(checksum(prior/'blocks.u32')==wm['index_sha256'] and wm['targets']==1000079360 and len(wm['train'])==101,'web index')
require(pin=='fd0839df6db800baf214fe6adbe5a63067266b5880139dac8010a0c3e4b797f2' and meta['tokenizer']==TOKENIZER and checksum(ROOT/'models/orgu88-v2.json')==TOKENIZER,'BILGE')
require(runtime_digest()=='8c433802c8e27521696dd30b1e2f44790675e0643564cbd1f615a1ab1fdaa018','runtime')
require(read(roots['bilge']/'packed.json')=={'bytes':68288357022,'tokens':9138586365},'volume pack')
with open('/tmp/orgu-validation.fps','rb') as f:
 proof=json.loads(f.readline());payload=f.read()
require(proof['sha256']==hashlib.sha256(payload).hexdigest(),'payload')
if proof['exact']:require(proof['sha256']=='578fb3573d3023408dd73b92b784ee0c79b54bac1680f3507110eb25da00afe5','validation SHA')
require(proof['pilot_pin']==pilot and len(proof['pilot_tokens'])==7 and proof['common_docs']>=5206,'test metadata')
p32=proof['pilot_hashes']+proof['common_hashes'];cuts=p32+proof['short8']*3
vv=np.frombuffer(payload,dtype='<u8')
require(len(vv)==cuts+proof['tiny_doc'] and p32>=306976 and proof['short8']>=1873 and proof['tiny_doc']>=1095,'test count')
log('PINS_OK',proof)
def holdout(vals):
 it=iter(vals); samples={};token_bytes=enc.tok.tokens
 for group in REVISIONS:
  texts=set()
  for _ in src[group]['files']:
   v=next(it)
   for a,b in zip(np.flatnonzero(v==87997),np.flatnonzero(v==87998),strict=True):
    texts.add(b''.join(map(token_bytes.__getitem__,v[a+1:min(a+6001,b)].tolist())).decode('utf8','ignore')[:1500])
  require(len(texts)>=1000,group)
  samples[group]=sorted(texts,key=lambda t:hashlib.sha256(t.encode()).digest())[:1000]
 digest=hashlib.sha256(json.dumps(samples,ensure_ascii=False).encode()).hexdigest()
 require(digest==read(PILOT/'report.json')['inputs']['data/orgu-v2/work/holdout.json'],'reference digest')
 for ss in samples.values():
  for s in ss: guard.add(enc.encode(s))
 log('HOLDOUT_PIN_OK',digest)
 return digest

def guard_setup(tmp):
 global guard,enc
 code=Path('lm/pretrain/guard.cpp').read_text()
 def patch(a,b):
  nonlocal code
  require(a in code,a); code=code.replace(a,b)
 patch('extern "C" void hashes',Path('short.cpp').read_text()+'\nextern "C" void hashes')
 patch('held.insert(p,p+n);','for(size_t j=0;j<n;++j) insert32(p[j]);')
 patch('held.insert(key);','insert32(key);')
 patch('held.count(', 'hit32(')
 patch('if(!documents.insert(h).second) {','if(end-start<9 && tiny.count(h)){mark(start,end+1,4);++nt;} if(!documents.insert(h).second) {')
 patch('windows(p,n,[&](size_t i,U h){','shortscan(p,n,[&](size_t a,size_t b){mark(a,b,4);++ns;}); windows(p,n,[&](size_t i,U h){')
 patch('windows(p,2049,[&]', '''shortscan(p,2049,[&](size_t,size_t){++count;});
        for(size_t a=0;a<2049;++a)if(p[a]==87997){
          U z=0;size_t j=a+1;
          for(;j<2049 && j<=a+7 && p[j]<87997;++j)z=z*mul+p[j]+1;
          if(j<2049 && p[j]==87998 && tiny.count(z)) ++count;
        }
        windows(p,2049,[&]''')
 (tmp/'guard.cpp').write_text(code)
 make_mix.HERE=tmp
 guard=Guard(tmp)
 for func in ['shortset','tinyset']:
  f=getattr(guard.lib,func);f.argtypes=[ctypes.c_void_p,ctypes.c_size_t];f.restype=None
 for func in ['shorts','tinies']:getattr(guard.lib,func).restype=ctypes.c_uint64
 guard.lib.shortset(vv[p32:cuts].ctypes.data,proof['short8'])
 guard.lib.tinyset(vv[cuts:].ctypes.data,proof['tiny_doc'])
 guard.add(vv[:p32],'hashes')
 enc=Encoder(tmp)
 phrases=0
 for _,p,q,a,b in pairs():
  for s in (p,q):
   for end in (a,b):guard.add(enc.encode(s+end),'phrase');phrases+=1
 require(phrases==288,'phrase count')
 vals=list(validation())
 digest=holdout(vals)
 valid=np.concatenate(vals)
 _,stats=guard.scan(valid);require(stats['docs']==35660,'val docs')
 guard.add(valid)
 log('VALIDATION_SEEDED',digest,len(valid),stats)
 return digest

def verify_batch(start):
 end=min(len(blocks),start+2048)
 n=0
 for j in range(start,end,256):
  x=blocks[np.arange(j,min(end,j+256))]
  require(x.min()>=0 and x.max()<=87998 and x.shape[1]==2049,'ids')
  n+=guard.matches(x)
 return end-start,n

def run(tmp):
 global blocks
 hd=guard_setup(tmp)
 entries=meta['train'][:145]+wm['train']
 require(len(entries)==246 and sum(e['tokens'] for e in entries[:145])==9138586365,'raw tokens')
 old=np.fromfile(prior/'blocks.u32',dtype='<u4').reshape(-1,2)
 require(len(old)==488320 and len(np.unique(old,axis=0))==len(old),'previous index')
 bg=[];wg=[];extra=[];counts=Counter();stats_all=Counter()
 for i,e in enumerate(entries):
  f=dataset_path(roots,e['path'])
  buf=f.read_bytes()
  require(hashlib.sha256(buf).hexdigest()==e['sha256'] and len(buf)==4*e['tokens'],str(f))
  before=guard.lib.shorts(),guard.lib.tinies()
  good,stats=guard.scan(np.frombuffer(buf,dtype='<u4'))
  del buf
  stats.update(short_hits=guard.lib.shorts()-before[0],tiny_document_hits=guard.lib.tinies()-before[1])
  require(stats['docs']==e.get('docs',0),str(f))
  stats_all.update(stats)
  def rows(a):return np.column_stack([np.full(len(a),i),a]).astype('<u4')
  n=len(good)
  if i<145:
   require(e['path']==f'bilge/{i:03d}.bin','BILGE path')
   bg.append(rows(good))
  else:
   j=i-145
   match=np.isin(good,old[old[:,0]==j,1])
   wg.append(rows(good[match]))
   if j>=15:extra.append(rows(good[~match]))
   else:n=int(match.sum())
  counts[e['group']]+=n*T
  e.update(stats,eligible_blocks=n)
  log('SCAN',i,e['path'],n,round(time.monotonic()-start,1))
  if i==144:require(stats_all['docs']==14350328-35660,'document count')
 rng=np.random.default_rng(77)
 bg,wg,extra=map(np.concatenate,(bg,wg,extra))
 need=len(old)-len(wg)
 require(0<=need<=len(extra),('insufficient web',need,len(extra)))
 if len(bg)%64:
  bg=np.delete(bg,rng.choice(len(bg),len(bg)%64,replace=False),axis=0)
 idx=np.concatenate([bg,wg,extra[np.sort(rng.choice(len(extra),need,replace=False))]])
 require(len(idx)%64==0 and len(np.unique(idx.view('<u8')))==len(idx),'unique')
 selected=Counter()
 for e,n in zip(entries,np.bincount(idx[:,0],minlength=len(entries)),strict=True):
  e['selected_tokens']=int(n)*T;selected[e['group']]+=int(n)*T
 require(len(idx)*T==sum(selected.values()) and sum(selected[g] for g in ['Cosmos','FineWeb2-HQ','Mogan'])==1000079360,'web targets')
 log('SELECTED',selected,'replacement',need,'stats',stats_all)
 folder=ROOT/'candidate'
 folder.mkdir()
 idx.tofile(folder/'blocks.u32')
 screen=dict(web_pin=wpin,bilge_pin=pin,window=32,validation_files=145,holdout_4000=hd,agreement_phrases=288,short_minimum=8,tiny='whole documents only',reference=proof,stats=stats_all,web_replaced=need)
 m=dict(format=1,mode='bilge-web',target_recipe=False,context=T,seed=77,tokenizer=TOKENIZER,pilot=pilot,lock=checksum(LOCK),train=entries,validation=meta['validation'],selected=selected,targets=len(idx)*T,available_before_rounding=counts,screening=screen,index_sha256=checksum(folder/'blocks.u32'),validation_sha256=meta['validation_sha256'])
 save(folder/'mix.json',m)
 mh=checksum(folder/'mix.json')
 (folder/'mix.sha256').write_text(mh+'\n')
 log('LOADER',mh)
 blocks,val=load_mix(folder,roots,mh)
 require(len(val)>=128,'validation')
 matches=nb=0
 with get_context('fork').Pool(7) as audit:
  for n,count in audit.imap(verify_batch,range(0,len(blocks),2048)):
   nb+=n;matches+=count
   if nb%131072==0:log('VERIFY',nb,matches)
 require(matches==0 and nb==len(blocks),'validation leak')
 r=dict(status='CPU_PASS',bilge_checked=True,files=len(entries),validation_files=145,mix_sha256=mh,selected=selected,targets=m['targets'],steps=m['targets']//N,blocks_read=nb,checked_32token_windows=nb*2018,matches=matches,screening=screen,validation_sha256=m['validation_sha256'],runtime_sha256=runtime_digest(),elapsed_s=round(time.monotonic()-start,1))
 save(folder/'cpu-receipt.json',r)
 require(not (ROOT/'dense-mix').exists(),'existing')
 folder.rename(ROOT/'dense-mix')
 log('CPU_PASS',json.dumps(r))
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as tmp:run(Path(tmp))
