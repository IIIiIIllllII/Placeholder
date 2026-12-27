import importlib.util
import tempfile
import unittest
from pathlib import Path
import numpy as np
import net,worlds,train

class ReasoningTest(unittest.TestCase):
    def test_all_three_vertex_graphs(self):
        # Independent set-based rule saturation, including cycles and self loops.
        for bits in range(512):
            a=np.array([(bits>>j)&1 for j in range(9)],bool).reshape(3,3)
            for s,t in [(0,0),(0,1),(1,0),(1,1)]:
                r=set(zip(*np.where(a)))
                while True:
                    old=r.copy()
                    if s: r |= {(v,u) for u,v in r}
                    if t: r |= {(u,w) for u,v in r for j,w in r if v==j}
                    if old==r: break
                self.assertEqual(r,set(zip(*np.where(worlds.closure(a,s,t)))))

    def test_labels_and_flips(self):
        for k,raw in worlds.bank(False,128).items():
            x,a,t,y=raw
            idx=np.arange(len(x))
            src=x[:,:,0].argmax(1)
            self.assertTrue(np.all(y.sum(1)==1))
            truth=worlds.closure(a,*worlds.RULES[k])[idx,src]
            np.testing.assert_array_equal(y,np.take_along_axis(truth,t,axis=1))
            for flag in np.flatnonzero(worlds.RULES[k])+1:
                cf=worlds.counterfactual(raw,flag)
                truth=worlds.closure(a,*cf[0][0,0,1:3])[idx,src]
                self.assertFalse(np.take_along_axis(truth,t,axis=1).any())
            if k=='depth3':
                self.assertFalse(np.take_along_axis((a | (a@a))[idx,src],t,axis=1)[y>0].any())

    def test_permutation(self):
        x,a,t,y=worlds.generate('joint',24,8,43)
        p=np.random.default_rng(44).permutation(8)
        m=net.NumpyNet(net.init(8,64,3),net.mapping(8,64,3),8)
        z=m.predict(worlds.prepare((x,a,t,y)))
        zz=m.predict(worlds.prepare((x[:,p],a[:,p][:,:,p],np.argsort(p)[t],y)))
        np.testing.assert_allclose(z,zz,atol=1e-5)

    def test_merge_and_portability(self):
        for mode in ('perm','sorted','hash','block','repeat'):
            c=net.init(8,64,2)
            h=net.mapping(8,64,2,'perm' if mode=='sorted' else mode)
            v,g=net.merge(c,h,32,mode)
            for i in np.unique(g):
                self.assertAlmostEqual(float(v[i]),float(c[h][g==i].mean()),places=6)
            if mode in ('hash','block'): # Non-nested direct control layouts.
                g=net.mapping(8,32,2,mode)
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'m.npz'
                train.save(p,v,g,8,mode,2)
                m=train.load(p)
                np.testing.assert_array_equal(m.h,g)
                np.testing.assert_array_equal(m.c,v)

    def test_gradient(self):
        b=worlds.prepare(worlds.generate('trans',5,7,32))
        h=net.mapping(8,32,63)
        c=net.init(8,32,3).astype(np.float64)
        teacher=np.random.default_rng(34).normal(size=(5,2))
        z,stack=net.forward(c,h,8,b)
        loss,g=net.objective(z,b[3],teacher)
        dc,_=net.backward(g,stack,b[2],h,len(c))
        def f(v):
            return net.objective(net.forward(v,h,8,b)[0],b[3],teacher)[0]
        eps=1e-6
        est=np.array([(f(c+r)-f(c-r))/(2*eps) for r in eps*np.eye(len(c))])
        np.testing.assert_allclose(est,dc,rtol=2e-5,atol=1e-7)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch unavailable')
    def test_torch_parity(self):
        import torch,torch_net
        torch.set_num_threads(1)
        b=worlds.prepare(worlds.generate('joint',9,7,398))
        teacher=np.random.default_rng(7).normal(size=(9,2)).astype(np.float32)
        for d,n in [(4,512),(16,128),(16,2)]:
            c,h=net.init(d,n,77),net.mapping(d,n,92)
            for target in [None,teacher]:
                z,stack=net.forward(c,h,d,b)
                loss,g=net.objective(z,b[3],target)
                dc,gw=net.backward(g,stack,b[2],h,n)
                m=torch_net.SharedTransformer(c,h,d)
                self.assertEqual(sum(v.numel() for v in m.parameters()),n)
                pred,full=m(*map(torch.as_tensor,b[:3]),inspect=True)
                value=torch_net.objective(pred,torch.as_tensor(b[3]),
                                          None if target is None else torch.as_tensor(target))
                value.backward()
                np.testing.assert_allclose(z,pred.detach().numpy(),rtol=1e-4,atol=1e-5)
                np.testing.assert_allclose(loss,value.item(),rtol=1e-4,atol=1e-5)
                np.testing.assert_allclose(gw,full.grad.numpy(),rtol=2e-4,atol=1e-5)
                np.testing.assert_allclose(dc,m.c.grad.numpy(),rtol=2e-4,atol=1e-5)

if __name__=='__main__': unittest.main()
