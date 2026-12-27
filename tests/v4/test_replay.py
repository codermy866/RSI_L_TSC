import unittest
from decision_v4.learn import *

class Checks(unittest.TestCase):
 def test_mask(self):
  p=np.array([[0,1],[1,4]])
  self.assertTrue(np.all(mask(p).sum(1)==2))
  self.assertTrue(np.array_equal(top(np.ones((2,20)),mask(p),2),p))
 def test_simultaneous(self):
  h=NS(i=np.repeat(np.arange(20),2),U=np.zeros((40,2)))
  t=NS(ids=np.arange(20),levels=[h])
  self.assertEqual(calibrate({'pair':np.c_[np.zeros(40),np.arange(40)]},t),37)
 def test_exact(self):
  h=NS(i=np.arange(2),U=np.array([[-2.,-1.,0.],[-2.,-3.,0.]]))
  t=NS(levels=[h],fan=2)
  self.assertEqual(oracle(t,True).argmax(1).tolist(),[1,0])
  self.assertEqual(oracle(t,False).argmax(1).tolist(),[2,2])
 def test_data(self):
  e,w,y=setup('enshi',17,4)
  self.assertTrue((e.c.labels==-1).all())
  ids=e.s['discover'][:8]
  t=build(e,w,ids,4,fan=3);self.assertTrue(all((h.m.sum(1)==h.depth).all() for h in t.levels))
  score(t,y)
  a=np.zeros_like(targets(t));u=run(t,a)[0]
  self.assertTrue(np.allclose(u.p,t.init))
  best=run(t,oracle(t,True))[0]
  self.assertTrue((best.utility>=u.utility-1e-10).all())
  a[:,-1]=1
  self.assertTrue(run(t,a,False)[0].calls.eq(1).all())
