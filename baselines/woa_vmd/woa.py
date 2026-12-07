import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import argparse,time,fcntl
import numpy as np
from xgboost import XGBRegressor
from common import read,write,load,direct_forecast
def parameters(x):
 return dict(max_depth=int(np.clip(np.rint(x[0]),1,12)),learning_rate=float(np.clip(x[1],.01,.3)),
  n_estimators=int(np.clip(np.rint(x[2]),100,400)),subsample=float(np.clip(x[3],.2,1.)))
def make_model(p):
 return XGBRegressor(**p,objective='reg:squarederror',tree_method='hist',device='cpu',n_jobs=1,random_state=77,multi_strategy='one_output_per_tree')
def tune(run,site):
 out=run/site/'woa';out.mkdir(parents=True,exist_ok=True)
 if (out/'complete.json').exists():return
 cfg=read(run/'paper_config.json')['WOA'];population=cfg['population'];budget=cfg['total_fitness_evaluations']
 x,y=load(run,site,'train');xv,yv=load(run,site,'valid')
 low=np.array([1,.01,100,.2]);high=np.array([12,.3,400,1.])
 rng=np.random.default_rng(77);positions=rng.uniform(low,high,(population,4))
 best=np.inf;best_position=None;best_params=None;history=[];cache={}
 if (out/'state.json').exists():
  state=read(out/'state.json');positions=np.array(state['positions']);best=state['best']
  best_position=np.array(state['best_position']);best_params=state['best_params']
  history=state.get('history',read(out/'history.json'));rng.bit_generator.state=state['rng_state']
  cache={tuple(r['cache_key']):r['validation_mse'] for r in history}
 for evaluation in range(len(history),budget):
  generation=evaluation//population;index=evaluation%population
  if generation:
   step=generation-1;updates=cfg['update_generations'];a=2*(1-step/max(1,updates-1))
   r1,r2,p=rng.random(3);A=2*a*r1-a;C=2*r2
   if p<.5:
    anchor=best_position if abs(A)<1 else positions[rng.integers(population)].copy()
    proposal=anchor-A*abs(C*anchor-positions[index])
   else:
    l=rng.uniform(-1,1)
    proposal=abs(best_position-positions[index])*np.exp(cfg['spiral_b']*l)*np.cos(2*np.pi*l)+best_position
   positions[index]=np.clip(proposal,low,high)
  params=parameters(positions[index]);key=(params['max_depth'],params['learning_rate'],params['n_estimators'],params['subsample'])
  began=time.time();cached=key in cache
  if cached:value=cache[key];model=None
  else:
   model=make_model(params);model.fit(x,y);pred=direct_forecast(model,xv)
   value=float(np.square(pred.astype(float)-yv).mean());cache[key]=value
  if not np.isfinite(value):raise FloatingPointError('Nonfinite WOA fitness')
  if value<best:
   best=value;best_position=positions[index].copy();best_params=params
   if model is None:model=make_model(params);model.fit(x,y)
   model.save_model(out/'best_xgboost.json')
  row=dict(evaluation=evaluation+1,generation=generation,whale=index,parameters=params,validation_mse=value,
   best_validation_mse=best,cached=cached,cache_key=list(key),elapsed_seconds=time.time()-began)
  history.append(row);write(out/'history.json',history)
  write(out/'state.json',dict(positions=positions.tolist(),best=best,best_position=best_position.tolist(),
   best_params=best_params,rng_state=rng.bit_generator.state,history=history))
  write(run/site/'status.json',dict(phase='WOA_XGBoost',**row,updated=time.time()))
  print(site,'WOA',evaluation+1,'validation',value,'best',best,flush=True)
 write(out/'best_params.json',dict(parameters=best_params,validation_mse=best,fitness='12-hour direct validation MSE',
  parameter_ranges=cfg['bounds'],algorithm='standard WOA with shrinking encirclement, spiral and random-whale exploration'))
 write(out/'complete.json',dict(evaluations=len(history),best_validation_mse=best,test_used=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--site',required=True);a=p.parse_args()
 lockdir=a.run/a.site/'woa';lockdir.mkdir(parents=True,exist_ok=True)
 lock=open(lockdir/'operation.lock','a');fcntl.flock(lock,fcntl.LOCK_EX)
 tune(a.run,a.site)
