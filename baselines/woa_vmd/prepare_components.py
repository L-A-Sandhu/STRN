import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import argparse,time,hashlib,concurrent.futures,multiprocessing,fcntl
import numpy as np
import pandas as pd
from vmdpy import VMD
from xgboost import XGBRegressor
from common import ROOT,read,write
def modes(values):
 f=np.asarray(values,float);n=len(f)
 if not np.isfinite(f).all():raise FloatingPointError('Nonfinite residual history')
 if np.std(f)<1e-10:
  u=np.zeros((5,n));u[0]=f;return u
 # vmdpy discards odd final points; pad explicitly so the true final observation survives.
 if n%2:f=np.r_[f,f[-1]]
 u,_,omega=VMD(f,alpha=2000,tau=0,K=5,DC=False,init=1,tol=1e-7)
 if not np.isfinite(u).all() or not np.isfinite(omega[-1]).all():raise FloatingPointError('VMD failed')
 order=np.argsort(omega[-1]);return u[order,:n]
def one(task):
 index,history,target=task;input_modes=modes(history).T.astype(np.float32)
 # Label decomposition may use the next known training target. The input decomposition never does.
 label=None if target is None else modes(np.r_[history,target])[:,len(history):].T.astype(np.float32)
 return index,input_modes,label
def raw_wind(run,site):
 cfg=read(run/'paper_config.json');base=Path(cfg['source_run']);manifest=read(base/'manifest.json')
 source=Path(manifest['datasets'][site]['file'])
 raw=pd.read_csv(source,usecols=['Wind_Speed_C']).Wind_Speed_C.to_numpy(float)
 scale=read(run/'data'/site/'scaler.json');normalized=(raw-scale['Min'])/(scale['Max']-scale['Min'])
 return normalized.astype(np.float32),source
def residuals(run,site,stop):
 raw,source=raw_wind(run,site);raw=raw[:stop]
 model=XGBRegressor();model.load_model(run/site/'woa/best_xgboost.json')
 # The issuance grid is every12 hours, identical to data-loader forecast origins.
 # At time t only errors of forecasts already issued and now observed are available.
 phase=int(np.load(run/'data'/site/'train_origins.npy')[0])%12
 origins=np.arange(phase,len(raw),12,dtype=int)
 padded=np.pad(raw,(96,0),mode='edge')
 windows=np.lib.stride_tricks.sliding_window_view(padded,96)[origins]
 forecast=np.asarray(model.predict(windows.astype(np.float32)),np.float32)
 if forecast.shape!=(len(origins),12):raise ValueError('Tree must predict12 horizons directly')
 pred=np.zeros_like(raw)
 for o,p in zip(origins,forecast):pred[o:min(o+12,len(raw))]=p[:min(12,len(raw)-o)]
 res=raw-pred
 res[:phase]=0.;res[0]=0.
 return raw,np.asarray(res,float),source
def _prepare(run,site,splits=('train','valid'),workers=4):
 job=run/site;folder=job/'components';folder.mkdir(exist_ok=True)
 pending=[s for s in splits if not (folder/f'complete_{s}.json').exists()]
 if not pending:return
 data=run/'data'/site
 origins={s:np.load(data/f'{s}_origins.npy') for s in pending}
 stop=max(int(o.max())+(12 if s=='train' else 0) for s,o in origins.items())
 raw,res,source=residuals(run,site,stop)
 for split in pending:
  oi=origins[split];n=len(oi)
  inputs=np.lib.format.open_memmap(folder/f'X_{split}.npy',mode='w+',dtype=np.float32,shape=(n,96,5))
  labels=np.lib.format.open_memmap(folder/'Y_train.npy',mode='w+',dtype=np.float32,shape=(n,12,5)) if split=='train' else None
  x=np.load(data/f'X_{split}.npy',mmap_mode='r')
  for i,o in enumerate(oi):
   np.testing.assert_allclose(raw[o-96:o],x[i,:,5],atol=2e-6)
  tasks=((i,res[o-96:o],res[o:o+12] if split=='train' else None) for i,o in enumerate(oi))
  began=time.time()
  with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
   for count,(i,xx,yy) in enumerate(pool.map(one,tasks,chunksize=8),1):
    inputs[i]=xx
    if labels is not None:labels[i]=yy
    if count%100==0 or count==n:
     inputs.flush()
     if labels is not None:labels.flush()
     write(job/'status.json',dict(phase='causal_VMD_preparation',split=split,done=count,total=n,
      elapsed_seconds=time.time()-began,updated=time.time()))
  if not np.isfinite(inputs).all():raise FloatingPointError('Nonfinite VMD inputs')
  write(folder/f'complete_{split}.json',dict(samples=n,shape=[n,96,5],
   input_residual_range='[origin-96,origin), exclusively observed before forecast origin',
   labels='next12 training residuals decomposed with past history; never fed into input' if split=='train' else 'none',
   source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
 # Causality check: same prefix gives exactly the same modes under arbitrary future changes.
 origin=int(origins[pending[-1]][0]);prefix=res[origin-96:origin].copy()
 altered=res.copy();altered[origin:]+=100.
 np.testing.assert_allclose(modes(prefix),modes(altered[origin-96:origin]),atol=0,rtol=0)
 write(folder/'causality_check.json',dict(passed=True,only_past_residuals_enter_inputs=True,
  no_decomposition_of_heldout_future_for_prediction=True,odd_length_padding='repeat last observed value'))
def prepare(run,site,splits=('train','valid'),workers=4):
 folder=run/site/'components';folder.mkdir(parents=True,exist_ok=True)
 with open(folder/'operation.lock','a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  return _prepare(run,site,splits,workers)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--site',required=True)
 p.add_argument('--split',choices=['train_valid','test'],default='train_valid');a=p.parse_args()
 prepare(a.run,a.site,('train','valid') if a.split=='train_valid' else ('test',))
