"""PyTorch CPU training backend. The only nn.Parameter is the global codebook."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from net import LAYERS, EPS

class SharedTransformer(nn.Module):
    def __init__(self,c,h,d):
        super().__init__()
        self.d=d
        self.c=nn.Parameter(torch.tensor(c))
        self.register_buffer("index",torch.as_tensor(h,dtype=torch.long),persistent=False)

    def forward(self,x,bias,t,inspect=False):
        d=self.d
        def rms(a):
            return a*torch.rsqrt(a.square().mean(-1,keepdim=True)+EPS)
        def heads(a):
            return a.reshape(*a.shape[:2],2,d//2).transpose(1,2)
        a=F.pad(x,(0,d-x.shape[-1]))
        full=self.c[self.index]
        if inspect: full.retain_grad()
        for w in full.reshape(LAYERS,8*d,d).unbind(0):
            qkv=w[:3*d].reshape(d,3*d)
            o=w[3*d:4*d]
            up=w[4*d:6*d].reshape(d,2*d)
            down=w[6*d:]
            q,k,v=map(heads,(a@qkv).chunk(3,dim=-1))
            p=torch.softmax((q@k.transpose(-2,-1))*(d//2)**-0.5+bias,dim=-1)
            u=(p@v).transpose(1,2).reshape_as(a)
            z=rms(a+u@o)
            a=rms(z+F.relu(z@up)@down)
        logits=4*a[:,:,0].gather(1,t)
        return (logits,full) if inspect else logits

def objective(z,y,teacher=None):
    loss=F.binary_cross_entropy_with_logits(z,y)
    if teacher is None:
        return loss
    temp=2.0
    p=torch.sigmoid(teacher/temp)
    kl=(F.binary_cross_entropy_with_logits(z/temp,p)-
        F.binary_cross_entropy_with_logits(teacher/temp,p))
    margin=(z[:,0]-z[:,1])-(teacher[:,0]-teacher[:,1])
    return .65*loss+.35*temp**2*kl+.01*margin.square().mean()

class TorchNet:
    def __init__(self,c,h,d):
        self.model=SharedTransformer(c,h,d)
        self.h,self.d=h,d
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=.003,foreach=False)
    @torch.no_grad()
    def predict(self,b):
        return self.model(*map(torch.as_tensor,b[:3])).numpy()
    def step(self,b,teacher,lr,diagnose=False):
        self.optimizer.param_groups[0]['lr']=lr
        self.optimizer.zero_grad(set_to_none=True)
        x,bias,t,y=map(torch.as_tensor,b)
        z,full=self.model(x,bias,t,inspect=True)
        loss=objective(z,y,None if teacher is None else torch.as_tensor(teacher))
        loss.backward()
        ratio=self.model.c.grad.abs().sum()/full.grad.abs().sum().clamp_min(1e-20)
        self.optimizer.step()
        return loss.item(),ratio.item()
    def values(self):
        return self.model.c.detach().numpy().copy()
