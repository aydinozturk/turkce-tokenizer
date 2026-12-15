import csv,json,random
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from pathlib import Path
random.seed(42)
wiki=pq.read_table('data/wiki.parquet',columns=['text'])['text'].to_pylist()
random.shuffle(wiki)
def boun(split):
 return [x[9:].strip() for x in open('data/'+split+'.conllu') if x.startswith('# text = ')]
tests=dict(wiki=[x[:1500] for x in wiki[:1500] if len(x)>300],boun=boun('test'),cnn=pq.read_table('data/cnn.parquet')['Icerik'].to_pylist())
tests.update(wiki2=[x[:1500] for x in wiki[61500:63500] if len(x)>300],
             imst=boun('imst'),opus=[r['tr'] for r in pq.read_table('data/opus.parquet')['translation'].to_pylist()])
web=pq.read_table('data/web.parquet')['text'].to_pylist()
articles=pq.read_table('data/articles.parquet')['Icerik'].to_pylist()
tests={k:list(dict.fromkeys(x.strip() for x in v if x and x.strip())) for k,v in tests.items()}
excluded=set(x for v in tests.values() for x in v)
news=[r['headline'] for r in csv.DictReader(open('data/news.csv'))]
prefixes={x[:100] for x in excluded}
train=list(dict.fromkeys(x.strip()[:3000] for x in wiki[1500:41500]+news+boun('train')+web+articles
                        if x and x.strip() and x.strip()[:100] not in prefixes))
lemmas=sorted({f[2] for line in open('data/train.conllu') if len(f:=line.split('\t'))==10 and f[2].isalpha() and len(f[2])>=3})
Path('models/lemmas.json').write_text(json.dumps(lemmas,ensure_ascii=False))
print(len(train),sum(map(len,train)),{k:len(v) for k,v in tests.items()},flush=True)
Path('data/test.json').write_text(json.dumps(tests,ensure_ascii=False))
t=Tokenizer(models.BPE())
t.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
t.decoder=decoders.ByteLevel()
t.train_from_iterator(train,trainer=trainers.BpeTrainer(vocab_size=52000,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False),length=len(train))
t.save('models/bpe.json')
