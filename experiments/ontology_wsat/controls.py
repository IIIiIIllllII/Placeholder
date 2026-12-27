"""Follow-up controls using a completed sweep; no updates to its checkpoints."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import worlds
from train import load,factory,init,mapping,logical

def run(path):
    cfg=json.loads((path/'config.json').read_text())
    seed,regime=cfg['seed'],cfg['regime']
    d,B,R=cfg['width'],cfg['base'],cfg['recover']
    N=logical(d)
    Net=factory(cfg['backend'])
    if cfg['backend']=='torch':
        import torch
        torch.set_num_threads(1)
    teacher=load(path/f'teacher_perm_{N}.npz',cfg['backend'])
    data=worlds.training(regime,cfg['count'],seed+11000)
    ev=worlds.evaluation(cfg['test'])
    batches=np.random.default_rng(seed+800).integers(len(data[0]),size=(B+12*R,cfg['batch']))
    target=np.stack([teacher.predict(worlds.batch(data,b)) for b in batches[B:]])
    rows=[]
    for n in (512,128,64,32,8,4,2):
        step=(N//n).bit_length()-1
        if n>N or n<cfg['floor']: continue
        s=load(path/f'progressive_sorted_{n}.npz',cfg['backend'])
        shuffled=np.random.default_rng(seed+n+551).permutation(s.h)
        model=Net(s.values(),shuffled,d)
        rows.append(dict(regime=regime,seed=seed,n=n,model='scramble',updates=B+step*R,
                         **worlds.score(model,ev)))
        if n<32: continue
        # Same examples, optimizer restarts and teacher timing as progressive.
        h=mapping(d,n,seed+701)
        for mode in ('fixed_schedule','oneshot'):
            if mode=='oneshot':
                # Reuse teacher's B updates, merge directly to n and recover for step*R.
                c=(np.bincount(h,weights=teacher.values()[teacher.h])/np.bincount(h)).astype(np.float32)
            else:
                model=Net(init(d,n,seed),h,d)
                for idx in batches[:B]:
                    model.step(worlds.batch(data,idx),None,cfg['lr'])
                c=model.values()
            for j in range(step):
                model=Net(c,h,d)
                for i in range(j*R,(j+1)*R):
                    model.step(worlds.batch(data,batches[B+i]),target[i],cfg['lr'])
                c=model.values()
            rows.append(dict(regime=regime,seed=seed,n=n,model=mode,updates=B+step*R,
                             **worlds.score(model,ev)))
    with open(path/'controls.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    run(p.parse_args().path)
