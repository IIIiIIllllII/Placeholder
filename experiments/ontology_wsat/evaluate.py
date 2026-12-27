"""Re-evaluate a portable model, or audit every row of a results directory."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from train import load,diagnostics
from worlds import score,evaluation
from memory import facts

def evaluate(path,backend,ev,oracle=None):
    m=load(path,backend)
    result=score(m,ev)
    if oracle is not None:
        table=np.load(path.parent/'table.npy')
        for key,target in [('recall',table),('changed',1-table)]:
            b=facts(np.arange(len(table)),target,oracle)
            result[key]=float(((m.predict(b)>0)==b[3]).mean())
    return {**result,**diagnostics(m.values(),m.h,m.d)}

def verify(root,backend):
    count=0
    for f in sorted(root.glob('*/*.csv')):
        if f.name not in ('metrics.csv','memory.csv'): continue
        config=f.parent/'config.json'
        size=json.loads(config.read_text())['test'] if config.exists() else 512
        ev=evaluation(size)
        with f.open() as stream:
            for row in csv.DictReader(stream):
                p=f.parent/row['checkpoint']
                results=evaluate(p,backend,ev,int(row['oracle']) if 'oracle' in row else None)
                for k,v in results.items():
                    if k in row and not np.isclose(float(row[k]),v,atol=1e-7,rtol=1e-7):
                        raise ValueError((p,k,v,row[k]))
                assert p.stat().st_size==int(row['npz_bytes'])
                count+=1
    if count==0: raise FileNotFoundError(root)
    print(f'{count} checkpoints verified')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('--backend',choices=['numpy','torch'],default='numpy')
    p.add_argument('--test',type=int,default=512)
    p.add_argument('--oracle',type=int,choices=[0,1])
    a=p.parse_args()
    if a.backend=='torch':
        import torch
        torch.set_num_threads(1)
    if a.path.is_dir(): verify(a.path,a.backend)
    else: print(json.dumps(evaluate(a.path,a.backend,evaluation(a.test),a.oracle),indent=2))
