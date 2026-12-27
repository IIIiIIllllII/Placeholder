"""Finite directed worlds. Model input contains only edges, source and schema."""
import numpy as np

TRAIN = ("edge","sym","trans")
TEST = TRAIN + ("joint","depth3")
RULES = {"edge":(0,0), "sym":(1,0), "trans":(0,1), "joint":(1,1), "depth3":(0,1)}

def closure(a, symmetric, transitive):
    """Least positive closure, no empty paths. A False is non-entailment."""
    b = a.copy()
    if symmetric:
        b = b | b.swapaxes(-1,-2)
    if transitive:
        for k in range(b.shape[-1]):
            b |= b[..., :, k:k+1] & b[..., k:k+1, :]
    return b

def generate(kind, count, size, seed):
    # Source is temporarily slot 0. Use exactly size edges per world, no loops.
    rng = np.random.default_rng(seed)
    sym, trans = RULES[kind]
    store = []
    left = count
    for _ in range(200):
        if left == 0:
            break
        bs = max(256, min(4096, left*3))
        scores = rng.random((bs,size,size),dtype=np.float32)
        scores[:,np.arange(size),np.arange(size)] = 2
        flat = scores.reshape(bs,-1)
        a = scores <= np.partition(flat,size-1,axis=1)[:,size-1,None,None]
        y = closure(a,sym,trans)[:,0]
        u = a | a.transpose(0,2,1)
        d1 = a[:,0]
        d2 = (d1[:,:,None] & a).any(1)
        u2 = (u[:,0,:,None] & u).any(1)
        if kind == 'edge':
            pos, neg = d1.copy(), (~y & (a[:,:,0] | d2))
        elif kind == 'sym':
            pos, neg = y & ~d1, ~y
        elif kind == 'trans':
            pos, neg = d2 & ~d1, ~y & u2
        elif kind == 'joint':
            # Requires both symmetry and transitivity, even accounting for longer paths.
            pos = u2 & ~u[:,0] & ~closure(a,False,True)[:,0]
            neg = ~y
        else:
            d3 = (d2[:,:,None] & a).any(1)
            pos, neg = d3 & ~d2 & ~d1, ~y
        pos[:,0] = neg[:,0] = False
        ok = np.where(pos.any(1)&neg.any(1))[0][:left]
        if not len(ok):
            continue
        targets = np.stack([(rng.random(mask.shape)*mask).argmax(1)[ok] for mask in [pos,neg]],axis=1)
        assert y[ok,targets[:,0]].all() and not y[ok,targets[:,1]].any()
        m = len(ok)
        perm = rng.random((m,size)).argsort(1)
        inv = perm.argsort(1)
        idx = np.arange(m)
        adj = a[ok][idx[:,None,None],perm[:,:,None],perm[:,None,:]]
        x = np.zeros((m,size,4),np.float32)
        x[idx,inv[:,0],0]=1
        x[:,:,1:] = [sym,trans,1]
        targets = inv[idx[:,None],targets]
        # Shuffle the two targets. No query identity or order is passed to the net.
        order = rng.random((m,2)).argsort(1)
        targets = np.take_along_axis(targets,order,axis=1)
        labels = (order==0).astype(np.float32)
        store.append((x,adj,targets,labels))
        left -= m
    if left: raise ValueError("Sampling failed, increase graph size.")
    return tuple(np.concatenate(c) for c in zip(*store))

def bank(train=True,count=4096,seed=913):
    return {k:generate(k,count,7 if train else 8,seed+100*i+(0 if train else 10000))
            for i,k in enumerate(TRAIN if train else TEST)}

def prepare(raw):
    x,a,t,y=raw
    mask = np.stack([a.swapaxes(1,2),a],1) | np.eye(x.shape[1],dtype=bool)
    return x,np.where(mask,np.float32(0),np.float32(-1e4)),t,y

def mix(pool):
    return tuple(np.concatenate(c) for c in zip(*pool.values()))

def batch(pool,idx):
    return prepare(tuple(c[idx] for c in pool))

def counterfactual(raw,rule):
    x,a,t,y=raw
    x=x.copy()
    x[:,:,rule]=0
    return x,a,t,np.zeros_like(y)

def audit(count=512,seed=409):
    """Unfiltered worlds, all non-source targets, all four rule settings."""
    rng=np.random.default_rng(seed)
    size=8
    a=rng.random((count,size,size))<1/(size-1)
    a[:,np.arange(size),np.arange(size)]=False
    raw=[]
    for s,t in [(0,0),(1,0),(0,1),(1,1)]:
        x=np.zeros((count,size,4),np.float32)
        x[:,0,0]=1
        x[:,:,1:]=[s,t,1]
        targets=np.tile(np.arange(1,size),(count,1))
        raw.append((x,a,targets,closure(a,s,t)[:,0,1:].astype(np.float32)))
    return tuple(np.concatenate(c) for c in zip(*raw))

def training(regime,count,seed):
    if regime=="heldout":
        return mix(bank(True,count,seed))
    if regime=="exposed":
        # Keep the total number of worlds and steps matched.
        return mix({k:generate(k,(count*3+i)//5,7,seed+100*i)
                    for i,k in enumerate(TEST)})
    raise ValueError(regime)

def evaluation(count=512):
    data=bank(False,count)
    flips={k+str(j):counterfactual(data[k],j) for k,j in
           [('sym',1),('trans',2),('joint',1),('joint',2),('depth3',2)]}
    allrows={**data,**flips,'audit':audit(count)}
    return {k:prepare(v) for k,v in allrows.items()}

def score(net,ev):
    pred={k:net.predict(b)>0 for k,b in ev.items()}
    out={}
    for k in TEST:
        correct=pred[k]==ev[k][3]
        out[k]=float(correct.mean())
        out[k+'_pair']=float(correct.all(1).mean())
        if k!='edge':
            pos=ev[k][3].astype(bool)
            ok=pred[k][pos]
            for f in pred:
                if f.startswith(k) and f!=k:
                    ok &= ~pred[f][pos]
            out[k+'_flip']=float(ok.mean())
    out['familiar']=float(np.mean([out[k] for k in TRAIN]))
    out['macro5']=float(np.mean([out[k] for k in TEST]))
    out['pair5']=float(np.mean([out[k+'_pair'] for k in TEST]))
    y=ev['audit'][3].astype(bool)
    p=pred['audit']
    out['audit_tpr']=float(p[y].mean())
    out['audit_tnr']=float((~p[~y]).mean())
    out['audit_ba']=(out['audit_tpr']+out['audit_tnr'])/2
    out['audit_all']=float((p==y).all(1).mean())
    return out
