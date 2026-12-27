"""NumPy reference. All learned scalars belong to c, including in dense mode."""
import numpy as np

LAYERS=4
EPS=1e-5

def logical(d):
    assert d>=4 and d%2==0
    return LAYERS*8*d*d

def mapping(d,n,seed,mode="perm"):
    N=logical(d)
    if N%n or n<1: raise ValueError("n must divide N")
    rng=np.random.default_rng(seed)
    if mode=="perm": return rng.permutation(N)%n
    if mode=="repeat": return np.arange(N)%n
    if mode=="hash": return rng.integers(n,size=N)
    if mode=="block":
        if n%4: raise ValueError("block=4")
        return ((rng.permutation(N//4)% (n//4))[:,None]*4+np.arange(4)).ravel()
    raise ValueError(mode)

def init(d,n,seed):
    return np.random.default_rng(seed+300).normal(0,0.55/d**.5,n).astype(np.float32)

def merge(c,h,n,mode):
    """Halve by nested classes. Sorted pairing needs a stored, data-dependent map."""
    if len(c)!=2*n: raise ValueError("halve only")
    if mode=="sorted":
        to=np.argsort(np.argsort(c,kind='stable'),kind='stable')//2
    else:
        to=np.arange(len(c))%n
    g=to[h]
    counts=np.bincount(g,minlength=n)
    return (np.bincount(g,weights=c[h],minlength=n)/np.maximum(counts,1)).astype(c.dtype),g

def rms(x):
    s=1/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+EPS)
    return x*s,s

def drms(dx,y,s):
    return (dx-y*np.mean(y*dx,axis=-1,keepdims=True))*s

def matgrad(a,b):
    return a.reshape(-1,a.shape[-1]).T @ b.reshape(-1,b.shape[-1])

def heads(x):
    b,v,d=x.shape
    return x.reshape(b,v,2,d//2).transpose(0,2,1,3)

def join(x):
    b,_,v,k=x.shape
    return x.transpose(0,2,1,3).reshape(b,v,2*k)

def forward(c,h,d,data):
    x,bias,t,y=data
    a=np.zeros((*x.shape[:2],d),dtype=c.dtype)
    a[:,:,:x.shape[-1]]=x
    stack=[]
    scale=(d//2)**-0.5
    for w in c[h].reshape(LAYERS,8*d,d):
        qkv=w[:3*d].reshape(d,3*d)
        o=w[3*d:4*d]
        up=w[4*d:6*d].reshape(d,2*d)
        down=w[6*d:]
        q,k,v=map(heads,np.split(a@qkv,3,axis=2))
        scores=(q@k.swapaxes(-1,-2))*scale+bias
        p=np.exp(scores-scores.max(axis=-1,keepdims=True))
        p/=p.sum(axis=-1,keepdims=True)
        u=join(p@v)
        z,s1=rms(a+u@o)
        f=np.maximum(z@up,0)
        r,s2=rms(z+f@down)
        stack.append((qkv,o,up,down,a,q,k,v,p,u,z,s1,f,r,s2))
        a=r
    return 4*np.take_along_axis(a[:,:,0],t,axis=1),stack

def backward(dlogit,stack,t,h,n):
    dx=np.zeros_like(stack[-1][-2])
    dx[np.arange(len(t))[:,None],t,0]=4*dlogit
    grads=[]
    for qkv,o,up,down,a,q,k,v,p,u,z,s1,f,r,s2 in reversed(stack):
        g=drms(dx,r,s2)
        df=(g@down.T)*(f>0)
        dz=drms(g+df@up.T,z,s1)
        du=heads(dz@o.T)
        dp=du@v.swapaxes(-1,-2)
        dv=p.swapaxes(-1,-2)@du
        ds=p*(dp-(p*dp).sum(axis=-1,keepdims=True))*q.shape[-1]**-0.5
        dq=ds@k
        dk=ds.swapaxes(-1,-2)@q
        da=np.concatenate([join(x) for x in (dq,dk,dv)],axis=-1)
        grads.append([matgrad(a,da),matgrad(u,dz),matgrad(z,df),matgrad(f,g)])
        dx=dz+da@qkv.T
    gw=np.concatenate([g.ravel() for row in reversed(grads) for g in row])
    return np.bincount(h,weights=gw,minlength=n).astype(gw.dtype),gw

def sigmoid(z): return 1/(1+np.exp(-z))

def objective(z,y,teacher=None):
    """CE + temperature-scaled KL + paired positive-minus-negative logit MSE."""
    ce=np.logaddexp(0,z)-y*z
    g=sigmoid(z)-y
    if teacher is None:
        return ce.mean(), g/z.size
    T=2.
    pt=sigmoid(teacher/T)
    kl=np.logaddexp(0,z/T)-pt*z/T-np.logaddexp(0,teacher/T)+pt*teacher/T
    # A signed difference in random target order has the same square as a semantic margin.
    delta=(z[:,0]-z[:,1])-(teacher[:,0]-teacher[:,1])
    loss=.65*ce.mean()+.35*T*T*kl.mean()+.01*np.mean(delta**2)
    grad=(.65*g+.35*T*(sigmoid(z/T)-pt))/z.size
    grad[:,0]+=.02*delta/len(y)
    grad[:,1]-=.02*delta/len(y)
    return loss,grad

class NumpyNet:
    def __init__(self,c,h,d):
        self.c,self.h,self.d=c.copy(),h,d
        self.m=np.zeros_like(c)
        self.v=np.zeros_like(c)
        self.i=0
    def predict(self,b):
        return forward(self.c,self.h,self.d,b)[0]
    def step(self,b,teacher,lr,diagnose=False):
        z,stack=forward(self.c,self.h,self.d,b)
        loss,g=objective(z,b[3],teacher)
        dc,gw=backward(g,stack,b[2],self.h,len(self.c))
        ratio=float(np.abs(dc).sum()/max(np.abs(gw).sum(),1e-20))
        self.i+=1
        self.m=.9*self.m+.1*dc
        self.v=.999*self.v+.001*dc**2
        self.c-=lr*(self.m/(1-.9**self.i))/(np.sqrt(self.v/(1-.999**self.i))+1e-8)
        return float(loss),ratio
    def values(self): return self.c.copy()
