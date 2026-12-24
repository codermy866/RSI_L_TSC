import unittest
from .readers import *

class Isolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path,_,cls.c,cls.s=next(folds())
    def test_hidden(self):
        c=self.c;i=self.s['confirm'][:5];m=np.zeros_like(c.available[i]);m[:,2]=1
        x=inputs(c,i,m);a=design(c,i,m,True);b=design(c,i,m,False)
        prior=c.evidence[i].copy();l=c.labels[i].copy()
        try:
            c.evidence[i]=np.where(m[:,:,None],prior,np.nan);c.labels[i]=1-l
            np.testing.assert_array_equal(a,design(c,i,m,True))
            np.testing.assert_array_equal(b,design(c,i,m,False))
            for att in [True,False]:
                model=Neural(att).eval()
                t=[torch.as_tensor(z) for z in x]
                with torch.no_grad():
                    p=model(*t)
                    t[1][~torch.as_tensor(m)]=999
                    torch.testing.assert_close(p,model(*t))
            states=inputs(c,i,m)[2]
            assert np.all(states[:,5:8]==0) and np.all(states[:,2]==2) and np.all(states[:,8:]==1)
        finally:c.evidence[i]=prior;c.labels[i]=l
    def test_order_and_missing(self):
        c=self.c
        fn,_=protocols(c,self.s,joblib.load(self.path/'reader.joblib'),17)
        i=self.s['confirm']
        for k,m in fn(i).items():
            assert not (m&~c.available[i]).any()
            if k in ['random','fixed_order']:assert (m.sum(1)==4).all()
        with self.assertRaises(ValueError):inputs(c,i,np.ones_like(c.available[i]))
    def test_identity(self):
        c=self.c;i=np.flatnonzero(c.available[:,:2].all(1))[:10];m=np.zeros_like(c.available[i]);m[:,0]=1
        assert not np.array_equal(design(c,i,m,True),design(c,i,m[:,[1,0,*range(2,20)]],True))
