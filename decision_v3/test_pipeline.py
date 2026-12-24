import unittest
from .rsi import *
class Pipeline(unittest.TestCase):
    def test_pair_and_mask(self):
        t=NS(i=np.arange(4),legal=np.zeros((4,20),bool))
        t.legal[:,[0,2,9]]=True
        s=np.full((4,20),10.)
        s[:,[0,2,9]]=0
        assert (pick(t,s)==20).all() and (pick(t,s,True)==0).all()
        p=softmax(scores(t,s),axis=1)
        assert np.all(p[:,1]==0) and (p[:,20]>0).all()
    def test_last(self):
        m=empty([0]);m[0,:3]=True
        t=NS(i=np.array([0]),m=m,B=4)
        f=lambda t:np.ones((1,20))
        np.testing.assert_equal(plan(f,t),f(t))
    def test_terminal(self):
        z=np.array([0.,1.,-2.]);y=np.array([0.,1.,1.])
        np.testing.assert_allclose(branch_gain(y,z,z+2,2),branch_gain(y,z,z+1,1)+branch_gain(y,z+1,z+2,1))
    def test_guard_with_single_call(self):
        for b in [1,2,4,6,8]:
            m=probe_mask(np.arange(6),b)
            assert (m.sum(1)<b).all()
            assert m.sum()==(0 if b==1 else 6)
