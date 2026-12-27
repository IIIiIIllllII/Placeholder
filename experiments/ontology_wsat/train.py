"""Reproducible fixed-N reverse sweeps and matched direct controls."""
import argparse,csv,json,os,platform,time
from pathlib import Path
import numpy as np
import worlds
from net import NumpyNet,init,logical,mapping,merge,LAYERS

def factory(backend):
    if backend=='numpy': return NumpyNet
    from torch_net import TorchNet
    return TorchNet

def flops(d,v):
    # Logical matmuls only, multiply-add=2; no softmax/RMS/activation/gather costs.
    return 2*v*logical(d)+4*LAYERS*v*v*d

def diagnostics(c,h,d):
    w=c[h].reshape(LAYERS,8*d,d)
    ranks=[]
    for row in w:
        q,k,v=np.split(row[:3*d].reshape(d,3*d),3,axis=1)
        ranks.extend(np.linalg.matrix_rank(m) for m in (q,k,v,row[3*d:4*d]))
    counts=np.bincount(h,minlength=len(c))
    return dict(rank_min=int(min(ranks)),rank_mean=float(np.mean(ranks)),used=int((counts>0).sum()),
                count_cv=float(counts.std()/counts.mean()))

def save(path,c,h,d,layout,seed):
    explicit=layout=='sorted'
    meta=dict(width=np.int32(d),layout=layout,map_seed=np.int64(seed),c=c)
    if explicit:
        meta['h']=h.astype(np.uint8 if len(c)<=256 else np.uint16 if len(c)<=65536 else np.uint32)
    np.savez(path,**meta)
    return path.stat().st_size

def load(path,backend='numpy'):
    with np.load(path,allow_pickle=False) as p:
        d=int(p['width'])
        c=p['c']
        h=p['h'].astype(np.int64) if 'h' in p else mapping(d,len(c),int(p['map_seed']),str(p['layout']))
    return factory(backend)(c,h,d)

def run(args):
    path=Path(args.out)/f'{args.regime}-{args.seed}'
    path.mkdir(exist_ok=True,parents=True)
    if (path/'metrics.csv').exists(): raise FileExistsError(f'Use a new --out directory: {path}')
    config={**vars(args),'numpy':np.__version__,'python':platform.python_version()}
    Net=factory(args.backend)
    if args.backend=='torch':
        import torch
        torch.set_num_threads(1)
        config.update(torch=torch.__version__)
    (path/'config.json').write_text(json.dumps(config,indent=2))
    start=time.perf_counter()
    D,B,R=args.width,args.base,args.recover
    N=logical(D)
    if N%args.floor or N//args.floor & (N//args.floor-1): raise ValueError('floor must be reached by halving')
    sizes=[N>>j for j in range(1,(N//args.floor).bit_length())]
    seed=args.seed
    map_seed=seed+701
    pool=worlds.training(args.regime,args.count,seed+11000)
    ev=worlds.evaluation(args.test)
    stream=np.random.default_rng(seed+800).integers(len(pool[0]),size=(B+len(sizes)*R,args.batch))
    history=[]
    trace=[]
    def learn(c,h,d,begin,end,kd,tag):
        model=Net(c,h,d)
        losses=[]; ratios=[]
        for i in range(begin,end):
            b=worlds.batch(pool,stream[i])
            T=teach[i] if kd else None
            loss,ratio=model.step(b,T,args.lr)
            if not np.isfinite(loss): raise FloatingPointError((tag,i))
            losses.append(loss); ratios.append(ratio)
            if (i-begin+1)%50==0 or i==end-1:
                trace.append(dict(run=tag,n=len(c),step=i+1,loss=float(loss),cancel_ratio=ratio))
        return model,float(np.mean(losses[-20:])),float(np.mean(ratios))
    def record(tag,layout,model,d,steps,kd_steps,loss='',ratio='',stage=0):
        h,c=model.h,model.values()
        n=len(c)
        name=f'{tag}_{layout}_{n}.npz'
        actual=save(path/name,c,h,d,layout,map_seed)
        res=worlds.score(model,ev)
        if not np.allclose(model.predict(ev['edge']),load(path/name,args.backend).predict(ev['edge']),atol=1e-5):
            raise ValueError("checkpoint mismatch")
        row=dict(seed=seed,regime=args.regime,backend=args.backend,model=tag,layout=layout,stage=stage,
                 width=d,N=len(h),n=n,m=len(h)/n,updates=steps,worlds=steps*args.batch,
                 node_tokens=steps*args.batch*7,kd_steps=kd_steps,
                 inference_matmul_flops=flops(d,8),train_matmul_proxy=3*steps*args.batch*flops(d,7),
                 teacher_forward_proxy=kd_steps*args.batch*flops(D,7),
                 fp32_bytes=4*n,map_bits_ideal=(len(h)*(n-1).bit_length() if layout=='sorted' else 64),
                 npz_bytes=actual,checkpoint=name,loss_last20=loss,grad_ratio=ratio,
                 **diagnostics(c,h,d),**res)
        history.append(row)
        print(tag,layout,n,*(f'{res[k]:.3f}' for k in ('familiar','joint','depth3','audit_ba')),flush=True)
    def fresh(d,n,layout='perm'):
        return init(d,n,seed),mapping(d,n,map_seed,layout)
    teacher,l,r=learn(*fresh(D,N),D,0,B,False,'teacher')
    record('teacher','perm',teacher,D,B,0,l,r)
    teach=np.stack([teacher.predict(worlds.batch(pool,idx)) for idx in stream])
    for tag,layout,kd in [('progressive','perm',True),('progressive','sorted',True),('progressive_ce','perm',False)]:
        c,h=teacher.values(),teacher.h
        for j,n in enumerate(sizes,1):
            a=B+(j-1)*R
            c,h=merge(c,h,n,layout)
            if kd: record('instant',layout,Net(c,h,D),D,a,a-B,stage=j)
            model,l,r=learn(c,h,D,a,a+R,kd,tag+'_'+layout)
            record(tag,layout,model,D,a+R,(a+R-B if kd else 0),l,r,j)
            c=model.values()
    for j,n in enumerate(sizes,1):
        end=B+j*R
        if args.controls=="few" and n not in (2048,512,128,32,8,2,sizes[-1]): continue
        for tag,kd in [('direct_ce',False),('direct_kd',True)]:
            model,l,r=learn(*fresh(D,n),D,0,end,kd,tag)
            record(tag,'perm',model,D,end,end if kd else 0,l,r,j)
        d=int((n/(8*LAYERS))**.5)
        if d>=4 and d%2==0 and logical(d)==n:
            for tag,kd in [('small_ce',False),('small_kd',True)]:
                model,l,r=learn(*fresh(d,n),d,0,end,kd,tag)
                record(tag,'perm',model,d,end,end if kd else 0,l,r,j)
        if n==128:
            for layout in ['repeat','hash','block']:
                model,l,r=learn(*fresh(D,n,layout),D,0,end,True,'layout_'+layout)
                record('layout_kd',layout,model,D,end,end,l,r,j)
    for data,name in [(trace,'trace'),(history,'metrics')]:
        with open(path/(name+'.csv'),'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
    print('seconds',round(time.perf_counter()-start,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,v in dict(seed=11,width=16,base=600,recover=160,batch=32,count=4096,test=512,floor=2).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--regime',choices=['heldout','exposed'],default='heldout')
    p.add_argument('--backend',choices=['torch','numpy'],default='torch')
    p.add_argument('--controls',choices=['all','few'],default='all')
    p.add_argument('--out',default='runs')
    run(p.parse_args())
