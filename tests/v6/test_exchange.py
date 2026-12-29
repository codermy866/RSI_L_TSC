import unittest
from decision_v6.model import *

class Exchange(unittest.TestCase):
 def test_identity(self):
  rng=np.random.default_rng(5)
  u=rng.normal(size=(6,5))
  def gaps(y):
   return np.array([exchange(y,i,j,a,b) for i,j in itertools.combinations(range(6),2) for a,b in itertools.combinations(range(5),2)])
  np.testing.assert_allclose(gaps(u),gaps(u+rng.normal(size=(6,1))+rng.normal(size=5)-.025))
  self.assertAlmostEqual(sum(gaps(u)**2),30*(double(u)**2).sum())
 def test_support(self):
  t=NS(i=np.arange(3),m=np.zeros((3,1)),L=np.array([[1,0,1],[1,0,1],[0,1,1]],bool))
  j,a,b=samples(t,17,20)
  self.assertTrue((t.L[j,a]&t.L[j,b]&(a!=b)).all())
  self.assertTrue((j==[1,0,2]).all())
 def test_hidden(self):
  e,_=reader('enshi',17)
  i=e.s['train'][:3]
  t=states(e,i,'A1')
  e.cache.clear();e.c.evidence[i,:8]=123;e.c.labels[:]=1
  s=states(e,i,'A1')
  for k in ('x','f','p','L','default'):np.testing.assert_allclose(getattr(t,k),getattr(s,k))
  self.assertTrue((~t.m[np.arange(len(t.i)),slots[t.default]]).all())
  s.site=e.c.centers[s.i];s.y=s.after=123
  self.assertFalse(hasattr(given(s),'after') or hasattr(given(s),'y'))
