import unittest
from decision_v7.study import *
class Gate(unittest.TestCase):
 def test_scores(self):
  p=np.full((2,114),.5)
  np.testing.assert_allclose(net(np.array([0,1]),p),np.tile(-cost,(2,1)),atol=1e-12)
  p[1,12:78]=.9
  self.assertAlmostEqual(net(np.array([0,1]),p)[1,0],2*np.log(1.8)-.025)
 def test_support(self):
  c=NS(labels=np.array([0,0,1,0,1,1]),initial=np.ones((6,2)))
  w,u=weights(c,np.arange(3),np.arange(3,6))
  self.assertAlmostEqual(w[:2].sum(),u[0])
 def test_no_self_choice(self):
  # The single patient with positive reward is always evaluated by a rule trained without it.
  q=np.tile([-1.,-1.,0.],(20,1));q[0,0]=100
  _,g=evaluate(q,2)
  self.assertLess(g[0],0)
 def test_holm(self):
  np.testing.assert_allclose(holm([.03,.01,.04]),[.06,.03,.06])
 def test_masks(self):
  def pred(i,m):return m.sum(1)
  x=paths(None,np.arange(3),pred)
  self.assertTrue((x[:,:12]==1).all() and (x[:,12:]==2).all())
