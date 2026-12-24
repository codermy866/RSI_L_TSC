import unittest
from .decision_math import *
class MathTests(unittest.TestCase):
 def test_parts(self):
    z=np.linspace(-13,13,99);d=np.cos(z)*3;y=np.arange(99)%2
    c,k,g=parts(z,d,y)
    assert k.min()>=-1e-10
    np.testing.assert_allclose(g,branch_gain(y,z,z+d,1),atol=1e-10)
    np.testing.assert_allclose(branch_gain(y,z,z,0),0)
 def test_quadrature(self):
    r=np.random.default_rng(172)
    a=[r.normal(size=60),r.random(60),r.normal(size=(60,2)),r.uniform(.1,2,(60,2))]
    for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
        t=[torch.tensor(v,device=device,requires_grad=True) for v in a]
        out=integral(*t)
        out[-1].sum().backward()
        assert all(torch.isfinite(x.grad).all() for x in t)
        np.testing.assert_allclose(value(*a),[v.detach().cpu().numpy() for v in out],atol=1e-10)
 def test_mirror(self):
    p=np.array([[.4,.6,0.]])
    v=mirror_step(p,np.array([[1,2,3]]),p>0)
    assert v[0,1]>.6 and not v[0,2] and np.isclose(v.sum(),1)
