from pathlib import Path
import json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
SITES=['cp_0342','up_0208','up_0209','up_0215','up_0216','up_0253']
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp')
 q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)
def load(run,site,split):
 data=run/'data'/site
 x=np.load(data/f'X_{split}.npy',mmap_mode='r')
 return np.asarray(x[:,:,5],np.float32),np.asarray(np.load(data/f'Y_{split}.npy'),np.float32)
def direct_forecast(model,wind,corrections=None,horizon=12):
 pred=np.asarray(model.predict(np.asarray(wind,np.float32)),np.float32)
 if pred.shape!=(len(wind),horizon):raise ValueError(f'Expected direct (N,12), got {pred.shape}')
 if corrections is not None:
  corrections=np.asarray(corrections,np.float32)
  if corrections.shape!=pred.shape:raise ValueError('Correction shape mismatch')
  pred=pred+corrections
 return pred
def metrics(a,p):
 a=np.asarray(a,float);p=np.asarray(p,float)
 def m(y,f):
  e=y-f;ss=np.square(y-y.mean()).sum()
  return dict(rmse=float(np.sqrt(np.square(e).mean())),mae=float(abs(e).mean()),r2=float(1-np.square(e).sum()/ss) if ss else None)
 return {**m(a,p),'per_lead':[dict(lead=h+1,**m(a[:,h],p[:,h])) for h in range(12)]}
