import json,numpy as np
counts=json.load(open('results/counts.json'))
if "Ek" in counts:
    counts["Örgü-52K"] = counts.pop("Ek")
rng=np.random.default_rng(71)
domains=['wiki2','imst','opus']
for name,d in counts.items():
    total=0
    samples=np.zeros(5000)
    for k in domains:
        a,b=np.array(d[k]),np.array(counts['Örgü-52K'][k])
        ix=rng.integers(len(a),size=(5000,len(a)))
        samples+=(1-b[ix].sum(1)/a[ix].sum(1))*100/3
        total+=(1-b.sum()/a.sum())*100/3
    print(name, sum(sum(d[k]) for k in domains),round(total,3),np.quantile(samples,[.025,.975]).round(3))
