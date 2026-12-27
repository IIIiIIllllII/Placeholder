"""Auxiliary multitask study: 256 fixed random labels vs graph rule execution.

One extra input channel can carry the exact bit, so this estimates an easy
upper control, not the performance of a learned retriever.
"""
import argparse,csv
from pathlib import Path
import numpy as np
from net import init,logical,mapping,merge
from train import factory,save
import worlds

def facts(keys,table,oracle):
    # Broadcast unsigned little-endian key bits as +/-1, plus presence marker.
    x=np.zeros((len(keys),7,14),np.float32)
    x[:,:,3]=1
    x[:,:,4]=1
    x[:,:,5:13]=2*((keys[:,None]>>np.arange(8))&1)[:,None,:]-1
    y=table[keys].astype(np.float32)
    if oracle: x[:,:,13]=2*y[:,None]-1
    a=np.zeros((len(keys),7,7),bool)
    # All nodes are identical. For the fact loss use only one designated target.
    return worlds.prepare((x,a,np.zeros((len(keys),1),np.int64),y[:,None]))

def run(seed,backend,out,base=1200,recover=240):
    root=Path(out)/f'memory-{seed}'
    root.mkdir(exist_ok=True,parents=True)
    if (root/'memory.csv').exists(): raise FileExistsError(root)
    rng=np.random.default_rng(seed+870)
    table=rng.permutation(np.arange(256)%2).astype(np.uint8)
    np.save(root/'table.npy',table)
    ev=worlds.evaluation()
    pool=worlds.training('exposed',4096,seed+11000)
    steps=base+12*recover
    idx=rng.integers(len(pool[0]),size=(steps,16))
    keys=rng.integers(256,size=(steps,16))
    Net=factory(backend)
    rows=[]
    for oracle in [False,True]:
        d=16; n=logical(d)
        c,h=init(d,n,seed),mapping(d,n,seed+701)
        fixed=facts(np.arange(256),table,oracle)
        swapped=facts(np.arange(256),1-table,oracle)
        start=0
        for stage in range(13):
            if stage:
                n//=2
                c,h=merge(c,h,n,'perm')
            model=Net(c,h,d)
            stop=start+(recover if stage else base)
            for i in range(start,stop):
                x,a,t,y=worlds.batch(pool,idx[i])
                xf,af,tf,yf=facts(keys[i],table,oracle)
                # One random target per graph (its order was randomized).
                b=(np.concatenate([np.pad(x,((0,0),(0,0),(0,10))),xf]),
                   np.concatenate([a,af]),np.concatenate([t[:,:1],tf]),
                   np.concatenate([y[:,:1],yf]))
                model.step(b,None,.003)
            c=model.values()
            start=stop
            name=f"{'oracle' if oracle else 'internal'}_{n}.npz"
            size=save(root/name,c,h,d,'perm',seed+701)
            rows.append(dict(seed=seed,backend=backend,oracle=int(oracle),n=n,N=8192,updates=stop,
                 graph_examples=stop*16,fact_examples=stop*16,table_bits=int(oracle)*256,
                 npz_bytes=size,checkpoint=name,
                 recall=float(((model.predict(fixed)>0)==fixed[3]).mean()),
                 changed=float(((model.predict(swapped)>0)==swapped[3]).mean()),**worlds.score(model,ev)))
            print(seed,oracle,n,rows[-1]['recall'],rows[-1]['macro5'],flush=True)
    with open(root/'memory.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--backend',choices=['numpy','torch'],default='torch')
    p.add_argument('--out',default='runs')
    a=p.parse_args()
    run(a.seed,a.backend,a.out)
