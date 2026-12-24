"""Local implementation from the pasted specification."""
import numpy as np
from scipy.special import expit,logsumexp
from numpy.polynomial.hermite import hermgauss
import torch
from torch.nn import functional as F
from functools import lru_cache

def parts(z,d,y,cost=.025):
    w=1+y;p=expit(z)
    C=w*(y-p)*d
    K=w*(np.logaddexp(0,z+d)-np.logaddexp(0,z)-p*d)
    return C,K,C-K-cost

def branch_gain(y,z0,z1,calls):
    return (1+y)*(np.logaddexp(0,z0)-np.logaddexp(0,z1)+y*(z1-z0))-.025*calls

def value(z,q,mu,sd,n=32):
    x,w=hermgauss(n);d=mu[...,None]+sd[...,None]*x*np.sqrt(2)
    c,k,g=parts(z[...,None,None],d,np.array([0.,1.])[:,None])
    return tuple(((v@w/np.sqrt(np.pi))*np.stack([1-q,q],-1)).sum(-1) for v in (c,k,g))

@lru_cache(None)
def nodes(n,device,dtype):
    x,w=hermgauss(n)
    return tuple(torch.as_tensor(t,device=device,dtype=dtype) for t in (x*np.sqrt(2),w/np.sqrt(np.pi)))
def integral(z,q,mu,sd,n=32):
    x,w=nodes(n,z.device,z.dtype)
    p=z.sigmoid()
    c=2*q*(1-p)*mu[...,1]-(1-q)*p*mu[...,0]
    v=F.softplus(z[...,None,None]+mu[...,None]+sd[...,None]*x,threshold=40)@w
    k=v-F.softplus(z,threshold=40)[...,None]-p[...,None]*mu
    k=(1-q)*k[...,0]+2*q*k[...,1]
    return c,k,c-k-.025

def mirror_step(prior,adv,legal,temp=1):
    x=np.where(legal,np.log(np.clip(prior,1e-300,1))+adv/temp,-np.inf)
    return np.exp(x-logsumexp(x,axis=-1,keepdims=True))
