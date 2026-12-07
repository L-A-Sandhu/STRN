import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
from pathlib import Path
import sys,json,argparse,pickle,gc,traceback,fcntl
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'Experiment/Src'))
sys.path.insert(0,str(Path(__file__).parent))
from models import build_tcn,suggest_tcn
import training_pipeline as pipeline
import model_loader
import tensorflow as tf
from tensorflow import keras
import optuna
original_factory=model_loader.load_model
_original_arrays=pipeline.arrays
def arrays(run,site,test=False):
 data=_original_arrays(run,site,test)
 if pipeline.read_json(run/'additional_config.json')['input_columns']=='wind_only':
  for k in list(data):
   if k.startswith('X_'):data[k]=data[k][:,:,5:6]
 return data
def factory(name,input_shape=(96,6),**kwargs):
 channels=1 if INPUT_COLUMNS=='wind_only' else 6
 if name=='standard_tcn':return build_tcn(input_shape=(96,channels),**kwargs)
 return original_factory(name,input_shape=(96,channels),**kwargs)
model_loader.load_model=factory;pipeline.arrays=arrays
def tune(run,site,family):
 cfg=pipeline.read_json(run/'config.json');folder=run/'studies'/site/family;folder.mkdir(parents=True,exist_ok=True)
 sampler_path=folder/'sampler.pkl'
 sampler=pickle.loads(sampler_path.read_bytes()) if sampler_path.exists() else optuna.samplers.TPESampler(seed=77,n_startup_trials=5)
 study=optuna.create_study(study_name=site+'_'+family,direction='minimize',sampler=sampler,
  storage='sqlite:///'+str(folder/'study.sqlite3'),load_if_exists=True)
 pending=list(study.get_trials(states=(optuna.trial.TrialState.RUNNING,)))
 while len(study.trials)<cfg['trials'] or pending:
  if pending:
   old=pending.pop(0);trial=optuna.trial.Trial(study,old._trial_id)
   trial_folder=folder/f'trial_{trial.number:03d}';params=pipeline.read_json(trial_folder/'params.json')
  else:
   trial=study.ask();params=suggest_tcn(trial) if family=='tcn' else __import__('experiment_config').suggest(trial,'lstm')
   trial_folder=folder/f'trial_{trial.number:03d}';pipeline.atomic_json(trial_folder/'params.json',params)
   sampler_path.write_bytes(pickle.dumps(study.sampler))
  try:
   model,info=pipeline.fit(run,site,family,'standard',params,trial_folder,True,trial.number)
   study.tell(trial,info['best_validation_mse']);del model
  except FloatingPointError as e:
   pipeline.atomic_json(trial_folder/'failure.json',dict(type='nonfinite',error=str(e)));study.tell(trial,state=optuna.trial.TrialState.FAIL)
  keras.backend.clear_session();gc.collect();sampler_path.write_bytes(pickle.dumps(study.sampler))
  pipeline.atomic_json(folder/'trials.json',[dict(number=t.number,state=t.state.name,value=t.value,parameters=t.params) for t in study.trials])
  if study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):
   chosen=pipeline.read_json(folder/f'trial_{study.best_trial.number:03d}'/'params.json')
   pipeline.atomic_json(folder/'best_params.json',dict(trial=study.best_trial.number,validation_mse=study.best_value,parameters=chosen))
 if not study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):raise RuntimeError('No successful TPE trials')
 pipeline.atomic_json(folder/'complete.json',dict(trials=len(study.trials),best_trial=study.best_trial.number))
def main(run,site,family,action):
 pipeline.configure_gpu()
 if action=='tune':tune(run,site,family)
 else:
  params=pipeline.read_json(run/'studies'/site/family/'best_params.json')['parameters']
  folder=run/'final'/site/family;folder.mkdir(parents=True,exist_ok=True)
  if not (folder/'metrics.json').exists():
   model,info=pipeline.fit(run,site,family,'standard',params,folder)
   pipeline.test_inference(run,site,family,'standard',model,folder)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--run',type=Path,required=True);a.add_argument('--site',required=True)
 a.add_argument('--family',choices=['lstm','tcn'],required=True);a.add_argument('--action',choices=['tune','final'],required=True)
 args=a.parse_args();INPUT_COLUMNS=pipeline.read_json(args.run/'additional_config.json')['input_columns']
 pipeline.WORKER_RUN=args.run;pipeline.WORKER_STATUS=args.run/'jobs'/args.site/f'{args.family}_{args.action}.json'
 gpu_lock=open(args.run/'baseline_gpu.lock','a');fcntl.flock(gpu_lock,fcntl.LOCK_EX)
 try:main(args.run,args.site,args.family,args.action)
 except Exception:
  error=traceback.format_exc();pipeline.atomic_json(args.run/'status.json',dict(phase='failed',error=error));print(error,flush=True)
  if any(t in error.lower() for t in ['resourceexhausted','out of memory','cuda_error_out_of_memory']):sys.exit(75)
  raise
