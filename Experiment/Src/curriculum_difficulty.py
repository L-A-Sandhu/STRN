import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def components(y):
    y=np.asarray(y,dtype=np.float64)
    a=np.repeat(y.reshape(-1,6,2).mean(-1),2,axis=1)
    slow=np.repeat(y.reshape(-1,3,4).mean(-1),4,axis=1)
    return np.stack([slow,a-slow,y-a],axis=1)

def features(x):
    w=np.asarray(x[:,:,5],dtype=np.float64)
    return np.concatenate([w.reshape(-1,24,4).mean(-1),w[:,-24:],
                           np.asarray(x[:,-1,:5],dtype=np.float64)],axis=1)

def build_ranking(x,y,origins,seed=77):
    n=len(y);f=features(x);pred=np.zeros_like(y,dtype=np.float64)
    fold_id=np.empty(n,dtype=int);folds=[]
    # Both sides of a held-out training block may be used for difficulty estimation.
    # This is cross-fitting, NOT a rolling forecast score. Validation/test never enter.
    for k,ids in enumerate(np.array_split(np.arange(n),5)):
        left=origins[ids[0]]-96;right=origins[ids[-1]]+12
        fit_ids=np.flatnonzero((origins+12<=left)|(origins-96>=right))
        scaler=StandardScaler().fit(f[fit_ids])
        model=Ridge(alpha=10.).fit(scaler.transform(f[fit_ids]),y[fit_ids])
        pred[ids]=model.predict(scaler.transform(f[ids]));fold_id[ids]=k
        folds.append(dict(fold=k,heldout_start=int(ids[0]),heldout_end=int(ids[-1]),
                          fit_samples=len(fit_ids),purged_samples=n-len(ids)-len(fit_ids)))
    yc=components(y);pc=components(pred)
    energy=np.mean(yc**2,axis=(0,2))
    energy[0]=np.var(yc[:,0,:])
    energy=np.maximum(energy,1e-8)
    errors=np.mean((yc-pc)**2,axis=2)
    score=np.mean(errors/energy,axis=1)
    # Stratify by month and training wind-level tertile; rank inside each stratum.
    month=np.asarray(x[:,-1,1])
    level=np.digitize(np.mean(x[:,:,5],axis=1),np.quantile(np.mean(x[:,:,5],axis=1),[1/3,2/3]))
    rank=np.zeros(n);rng=np.random.default_rng(seed);tie=rng.uniform(0,1e-12,n)
    for m in np.unique(month):
        for q in range(3):
            ids=np.flatnonzero((month==m)&(level==q))
            if len(ids):
                ids=ids[np.argsort(score[ids]+tie[ids])]
                rank[ids]=(np.arange(len(ids))+.5)/len(ids)
    order=np.lexsort((score+tie,rank))
    return dict(order=order,score=score,component_errors=errors,component_energy=energy,
                reference_predictions=pred,reference_mse=np.mean((y-pred)**2,axis=1),
                fold_id=fold_id,folds=folds)
