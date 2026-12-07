import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from pathlib import Path
import sys,json,time,math,argparse,subprocess,pickle,traceback,hashlib,csv,gc
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"Experiment/Src"))
from training_pipeline import atomic_json,read_json,metrics,configure_gpu
PROTOCOL={"seed":77,"trials":20,"search_space":{"d_model":[16,32,64,128,256,512],"dropout":[0.,.7]},
 "fixed":{"seq_len":96,"pred_len":12,"enc_in":6,"cycle":24,"attention_heads":4,"attention_dropout":.5,"use_revin":True,"MLP_blocks":2},
 "selection":"standard TQNet only; per-site validation MSE; proposed reuses selected settings",
 "loss":"MSE on Wind_Speed_C only; all six input columns retained",
 "batch_size":256,"microbatch_size":16,"gradient_accumulation":"16 microbatches; one Adam update per 256 examples",
 "tuning":{"epochs":15,"patience":3,"lr":1e-4},
 "final":{"epochs":500,"patience":12,"lr":1e-4,"lr_patience":3,"lr_factor":.2,"min_lr":1e-6},
 "precision":"float32; TF32 disabled; XLA",
 "proposed_placement":"two native GELUs replaced by GFW activations over ordered causal-prefix representations",
 "source":"Experiment/TQNet/Upstream/models/TQNet.py",
 "test_use":"inference only after best validation checkpoint selection"}
def alive(pid):
 try:return Path(f"/proc/{pid}/stat").read_text().split(") ")[1][0] not in "ZX"
 except FileNotFoundError:return False

def arrays(run,site,split):
 x=np.load(run/"data"/site/("X_"+split+".npy"),mmap_mode="r")
 y=np.load(run/"data"/site/("Y_"+split+".npy"),mmap_mode="r")
 origins=np.load(run/"data"/site/(split+"_origins.npy"))
 return x,y,(origins%24).astype(np.int32)

def padded_batch(x,y,cycle,indices,size):
 n=len(indices)
 if n<size:indices=np.pad(indices,(0,size-n),mode="edge")
 return np.asarray(x[indices]),np.asarray(y[indices]),np.asarray(cycle[indices]),np.r_[np.ones(n,np.float32),np.zeros(size-n,np.float32)]

def graph_steps(model):
 import tensorflow as tf
 model.optimizer.build(model.trainable_variables)
 micro=16;batch=256
 @tf.function(jit_compile=True,reduce_retracing=True)
 def train(x,y,cycle,weight):
  accumulated=tuple(tf.zeros_like(v) for v in model.trainable_variables)
  denominator=tf.reduce_sum(weight)
  def step(start,gradients,total):
   with tf.GradientTape() as tape:
    mx=tf.slice(x,[start,0,0],[micro,96,6])
    mc=tf.slice(cycle,[start],[micro])
    pred=model({"history":mx,"cycle_index":mc},training=True)
    loss=tf.reduce_sum(tf.reduce_mean((pred-tf.slice(y,[start,0],[micro,12]))**2,-1)*tf.slice(weight,[start],[micro]))/denominator
   g=tape.gradient(loss,model.trainable_variables)
   return start+micro,tuple(a+b for a,b in zip(gradients,g)),total+loss
  _,gradients,loss=tf.while_loop(lambda start,*_:start<batch,step,(0,accumulated,tf.constant(0.,tf.float32)),
    maximum_iterations=batch//micro,parallel_iterations=1)
  model.optimizer.apply_gradients(zip(gradients,model.trainable_variables))
  return loss
 @tf.function(jit_compile=True,reduce_retracing=True)
 def predict(x,cycle):return model({"history":x,"cycle_index":cycle},training=False)
 return train,predict

def predict_all(model_predict,x,cycle):
 pieces=[]
 for start in range(0,len(x),16):
  a=np.asarray(x[start:start+16]);c=np.asarray(cycle[start:start+16]);n=len(a)
  if n<16:a=np.pad(a,((0,16-n),(0,0),(0,0)),mode="edge");c=np.pad(c,(0,16-n),mode="edge")
  pieces.append(np.asarray(model_predict(a,c))[:n])
 return np.concatenate(pieces)

def fit(run,site,variant,params,folder,tuning=False):
 import tensorflow as tf
 from tqnet_tf import build_model
 folder.mkdir(parents=True,exist_ok=True)
 status={"site":site,"family":"tqnet","variant":variant,"phase":"tuning" if tuning else "final_training","pid":os.getpid(),"parameters":params}
 def update(**values):atomic_json(folder/"status.json",{**status,**values,"updated":time.time()})
 update(stage="building")
 atomic_json(folder/"configuration.json",{"site":site,"family":"tqnet","variant":variant,"parameters":params,
  "protocol":PROTOCOL,"scaler":read_json(run/"data"/site/"scaler.json")})
 model=build_model(variant=="proposed",**params)
 state=read_json(folder/"state.json",{})
 if state and (folder/"last.keras").exists():model=tf.keras.models.load_model(folder/"last.keras")
 train,predict=graph_steps(model)
 x,y,c=arrays(run,site,"train");vx,vy,vc=arrays(run,site,"valid")
 history=read_json(folder/"history.json",[]) if state else []
 best=state.get("best",math.inf);best_epoch=state.get("best_epoch",0)
 bad=state.get("bad",0);plateau=state.get("plateau",0);start=state.get("epoch",0)
 settings=PROTOCOL["tuning" if tuning else "final"];began=time.time()
 for epoch in range(start+1,settings["epochs"]+1):
  if bad>=settings["patience"]:break
  order=np.random.default_rng(77+epoch).permutation(len(x));total=0.;count=0
  for step,offset in enumerate(range(0,len(x),256),1):
   indices=order[offset:offset+256];n=len(indices)
   a,b,cc,w=padded_batch(x,y,c,indices,256)
   loss=float(train(a,b,cc,w))
   if not np.isfinite(loss):raise FloatingPointError("Nonfinite training loss")
   total+=loss*n;count+=n
   update(stage="training",epoch=epoch,max_epochs=settings["epochs"],step=step,steps=math.ceil(len(x)/256),
     train_loss=total/count,learning_rate=float(model.optimizer.learning_rate.numpy()),best_validation=None if best==math.inf else best)
  vp=predict_all(predict,vx,vc);val=float(np.mean((vp-np.asarray(vy))**2,dtype=np.float64))
  if not np.isfinite(val):raise FloatingPointError("Nonfinite validation loss")
  if val<best:
   best=val;best_epoch=epoch;bad=0;plateau=0;model.save_weights(folder/"best.weights.h5")
  else:bad+=1;plateau+=1
  if not tuning and plateau>=3:
   model.optimizer.learning_rate.assign(max(1e-6,float(model.optimizer.learning_rate.numpy())*.2));plateau=0
  row={"epoch":epoch,"train_loss":total/count,"validation_loss":val,"best_epoch":best_epoch,"bad_epochs":bad,
      "learning_rate":float(model.optimizer.learning_rate.numpy()),"elapsed_seconds":time.time()-began}
  model.save(folder/"last.tmp.keras");(folder/"last.tmp.keras").replace(folder/"last.keras")
  history.append(row);atomic_json(folder/"history.json",history)
  atomic_json(folder/"state.json",{"epoch":epoch,"best":best,"best_epoch":best_epoch,"bad":bad,"plateau":plateau})
  update(stage="epoch_complete",**row)
  print(site,"tqnet",variant,"epoch",epoch,"validation",val,flush=True)
 model.load_weights(folder/"best.weights.h5")
 info={"best_validation_mse":best,"best_epoch":best_epoch,"epochs":history[-1]["epoch"],
  "trainable_parameters":int(sum(np.prod(v.shape) for v in model.trainable_variables))}
 atomic_json(folder/"fit_metrics.json",info)
 if not tuning:model.save(folder/"best.keras")
 return model,predict,info

def tune(run,site):
 import tensorflow as tf
 import optuna
 folder=run/"tqnet/studies"/site/"tqnet";folder.mkdir(parents=True,exist_ok=True)
 sampler_path=folder/"sampler.pkl"
 sampler=pickle.loads(sampler_path.read_bytes()) if sampler_path.exists() else optuna.samplers.TPESampler(seed=77,n_startup_trials=5)
 study=optuna.create_study(study_name=site+"_standard_tqnet",direction="minimize",sampler=sampler,
    storage="sqlite:///"+str(folder/"study.sqlite3"),load_if_exists=True)
 pending=list(study.get_trials(states=(optuna.trial.TrialState.RUNNING,)))
 while len(study.trials)<20 or pending:
  if pending:
   trial=optuna.trial.Trial(study,pending.pop(0)._trial_id)
   params=read_json(folder/f"trial_{trial.number:03d}"/"params.json")
  else:
   trial=study.ask()
   params={"d_model":trial.suggest_categorical("d_model",[16,32,64,128,256,512]),"dropout":trial.suggest_float("dropout",0.,.7)}
  target=folder/f"trial_{trial.number:03d}";target.mkdir(exist_ok=True)
  atomic_json(target/"params.json",params);sampler_path.write_bytes(pickle.dumps(study.sampler))
  try:
   model,predict,info=fit(run,site,"standard",params,target,True)
   study.tell(trial,info["best_validation_mse"]);del model,predict
  except FloatingPointError as e:
   atomic_json(target/"failure.json",{"error":str(e)});study.tell(trial,state=optuna.trial.TrialState.FAIL)
  tf.keras.backend.clear_session();gc.collect()
  sampler_path.write_bytes(pickle.dumps(study.sampler))
  atomic_json(folder/"trials.json",[{"number":t.number,"state":t.state.name,"value":t.value,"parameters":t.params} for t in study.trials])
  if study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):
   t=study.best_trial
   atomic_json(folder/"best_params.json",{"trial":t.number,"validation_mse":t.value,"parameters":read_json(folder/f"trial_{t.number:03d}"/"params.json")})
 if not study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):raise RuntimeError("No successful TQNet trials")
 atomic_json(folder/"complete.json",{"trials":len(study.trials),"best_trial":study.best_trial.number})

def final(run,site,variant):
 params=read_json(run/"tqnet/studies"/site/"tqnet/best_params.json")["parameters"]
 folder=run/"tqnet/final"/site/"tqnet"/variant
 if (folder/"metrics.json").exists():return
 model,predict,info=fit(run,site,variant,params,folder)
 x,y,c=arrays(run,site,"test")
 scaled=predict_all(predict,x,c).astype(float)
 scaler=read_json(run/"data"/site/"scaler.json");lo,hi=scaler["Min"],scaler["Max"]
 actual=np.load(run/"data"/site/"Y_test_original.npy")
 np.testing.assert_allclose(np.asarray(y,dtype=float)*(hi-lo)+lo,actual,rtol=1e-6,atol=2e-6)
 prediction=scaled*(hi-lo)+lo
 result={"site":site,"family":"tqnet","variant":variant,**metrics(actual,prediction),"windows":len(actual),
  "Min":lo,"Max":hi,"per_lead":[{"lead":j+1,**metrics(actual[:,j],prediction[:,j])} for j in range(12)]}
 np.savez_compressed(folder/"test_predictions.npz",actual=actual,prediction=prediction,prediction_scaled=scaled,
   origins=np.load(run/"data"/site/"test_origins.npy"))
 atomic_json(folder/"metrics.json",result)
 atomic_json(folder/"hyperparameter_selection.json",read_json(run/"tqnet/studies"/site/"tqnet/best_params.json"))
 atomic_json(folder/"status.json",{"phase":"complete","site":site,"variant":variant,"updated":time.time()})
