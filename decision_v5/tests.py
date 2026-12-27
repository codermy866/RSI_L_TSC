import unittest
from .exact import *
class Feedback(unittest.TestCase):
 def test_known_relocation(self):
  u=np.array([[[1.,0]],[[0.,1]],[[0.,1]]])
  a=np.array([[0],[1],[1]])
  s,z,ok=group_score(u,a,[0,0,1],71)
  self.assertAlmostEqual(s['effect'],1/3)
  self.assertAlmostEqual(s['assignment_sd'],1/3)
  self.assertAlmostEqual(s['matched'],.5)
  self.assertEqual(ok.tolist(),[True,True,False])
 def test_constant_policy(self):
  u=np.random.default_rng(3).normal(size=(7,3,4))
  a=np.zeros((7,3),int)
  s,z,_=group_score(u,a,[1]*7,1)
  np.testing.assert_allclose(z,0,atol=1e-12)
 def test_equal_blind_covariates(self):
  e,w,y=setup('enshi',17,4)
  t=build5(e,w,e.s['discover'],4,2,'fixed')
  v=t.x.copy();e.cache={};e.c.evidence[t.i]=123
  s=build5(e,w,t.i,4,2,'fixed')
  np.testing.assert_array_equal(v,s.x)
  np.testing.assert_array_equal(t.plans,s.plans)
  self.assertFalse(np.array_equal(t.f,s.f))
 def test_missing(self):
  e,w,y=setup('enshi',17,4)
  t=build5(e,w,e.s['discover'],4,2,'fixed')
  for j in range(len(t.i)):
   self.assertEqual(len({tuple(sorted(p)) for p in t.plans[j]}),4)
   self.assertTrue(e.c.available[t.i[j],t.plans[j]].all())
if __name__=='__main__':unittest.main()
