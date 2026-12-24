from .rsi import *
from scipy.special import ndtr
from .decision_math import value

def mechanisms(env,t,folder):
    i,a=np.nonzero(t.legal)
    w=t.weights[i]/t.legal.sum(1)[i]
    d=t.d[i,a];z=t.z[i];y=t.y[i]
    k=np.array([np.any(t.m[:,mods[:-1]==name],1) for name in ['HPV','TCT','Colpo','OCT']])
    tab=pd.DataFrame(dict(source=env.c.centers[t.i[i]],depth=t.m.sum(1)[i],slot=np.array(env.c.slots)[a],mod=mods[a],hpv=env.c.available[t.i[i],0],seen=(np.array([1,2,4,8])@k)[i],w=w,C=t.C[i,a],K=t.K[i,a],G=t.G[i,a],correct=t.C[i,a]>0,d=d,d2=d*d,wrong=np.where(y,expit(z+d)<.05,expit(z+d)>.95)))
    tables=[]
    for keys in [['mod'],['mod','source','depth','slot','hpv','seen'],['slot','mod','depth']]:
        m=tab.copy()
        vals=['C','K','G','correct','d','d2','wrong']
        m[vals]=m[vals].multiply(m.w,axis=0)
        gd=m.groupby(keys)[['w']+vals].sum()
        gd[vals]=gd[vals].div(gd.w,axis=0)
        gd['var_d']=gd.d2-gd.d**2
        tables.append(gd.reset_index().assign(strata='+'.join(keys)))
    pd.concat(tables).to_csv(folder/'mechanism.csv',index=False)
    b=t.legal[:,0]&t.legal[:,2:5].any(1)
    d=t.G[b,0]-np.nanmean(np.where(t.legal[b,2:5],t.G[b,2:5],np.nan),1)
    np.savez_compressed(folder/'states.npz',i=t.i,m=t.m,sources=t.sources,d=t.d,C=t.C,K=t.K,G=t.G,legal=t.legal,w=t.weights)
    # Pair synergy at the empty state, per pair of services.
    ix=np.where(t.m.sum(1)==0)[0];aa,bb=np.triu_indices(20,1);r,j=np.nonzero(t.legal[ix][:,aa]&t.legal[ix][:,bb])
    a,b2=aa[j],bb[j];r=ix[r];mm=np.eye(20,dtype=bool)[a]|np.eye(20,dtype=bool)[b2]
    z=logit(env.predict(t.i[r],mm))
    interaction=branch_gain(t.y[r],t.z[r],z,2)-t.G[r,a]-t.G[r,b2]
    pd.DataFrame(dict(first=np.array(env.c.slots)[a],second=np.array(env.c.slots)[b2],interaction=interaction)).groupby(['first','second']).interaction.agg(['size','mean']).to_csv(folder/'interactions.csv')
    return dict(identity_error=t.err,minK=t.K.min(),hpv_colpo=np.average(d,weights=t.weights[b]),states=len(t.i),branches=len(i)+len(t.i))
@torch.no_grad()
def diagnostics(model,t):
    x=tensor(t.x);q=model.q(x).cpu().numpy().astype(float);i,a=np.nonzero(t.legal)
    mu,sd,*_=[v.cpu().numpy()[i,a].astype(float) for v in unpack(model.raw(x))]
    z=t.z[i];p=q[i];d=t.d[i,a]
    cat=np.stack([1-p,p],1)
    resid=(d[:,None]-mu)/sd
    cdf=(ndtr(resid)*cat).sum(1)
    w=t.weights[i]/t.legal.sum(1)[i]
    f=lambda v:np.average(v,weights=w)
    approx=value(z,p,mu,sd)[2];ref=value(z,p,mu,sd,64)[2]
    rng=np.random.default_rng(17)
    j=rng.choice(len(i),min(128,len(i)),replace=False)
    y=rng.random((len(j),2048))<p[j,None]
    sim=rng.normal(mu[j[:,None],y.astype(int)],sd[j[:,None],y.astype(int)])
    mc=parts(z[j,None],sim,y.astype(float))[2].mean(1)
    ece=sum(abs(np.sum(t.weights[k]*(q[k]-t.y[k]))) for h in range(10) for k in [np.minimum(9,(q*10).astype(int))==h])/sum(t.weights)
    return dict(q_brier=np.average((q-t.y)**2,weights=t.weights),q_ece=ece,nll=f(-np.log((np.exp(-.5*resid**2)/sd/np.sqrt(2*np.pi)*cat).sum(1).clip(1e-100))),rmse=np.sqrt(f(((mu*cat).sum(1)-d)**2)),coverage=f((cdf>=.05)&(cdf<=.95)),GH_error=max(abs(approx-ref)),MC_mae=np.mean(abs(ref[j]-mc)))
