import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import argparse,json,time,math,sys,subprocess,traceback,hashlib,pickle,csv
from pathlib import Path
import numpy as np
from experiment_config import SETTINGS,SPACE,suggest

WORKER_STATUS=None
WORKER_RUN=None

def atomic_json(path,value):
 path=Path(path)
 if WORKER_STATUS is not None and path==WORKER_RUN/"status.json":path=WORKER_STATUS
 path.parent.mkdir(parents=True,exist_ok=True)
 temporary=path.with_suffix(path.suffix+".tmp")
 temporary.write_text(json.dumps(value,indent=2,allow_nan=False))
 temporary.replace(path)
def read_json(path,default=None):
 try:return json.loads(Path(path).read_text())
 except (FileNotFoundError,json.JSONDecodeError):return default

def prepare(run,dataset_dir):
 from data_loader import WindDatasetLoader
 import pandas as pd
 loader=WindDatasetLoader(dataset_dir)
 datasets=loader.load();manifest={"datasets":{},"input_shape":[None,96,6],"output_shape":[None,12],"data_protocol_version":2,"window_alignment":"shared_00_12_hour_grid"}
 for info in loader.dataset_info_:
  site=info["id"];data=datasets[site];folder=run/"data"/site;folder.mkdir(parents=True,exist_ok=True)
  for name in ("X_train","Y_train","X_valid","Y_valid","X_test","Y_test"):np.save(folder/(name+".npy"),getattr(data,name))
  raw=pd.read_csv(info["file"]).Wind_Speed_C.to_numpy(float)
  for split,ix in info["origins"].items():np.save(folder/(split+"_origins.npy"),ix)
  origins=info["origins"]["test"]
  np.save(folder/"test_origins.npy",origins)
  np.save(folder/"Y_test_original.npy",raw[origins[:,None]+np.arange(12)])
  stats={"min":float(raw.min()),"max":float(raw.max()),"mean":float(raw.mean()),"std":float(raw.std())}
  scaler={"Min":data.Min,"Max":data.Max,"feature_min":info["feature_min"],"feature_max":info["feature_max"],
    "training_rows":[0,info["train_end"]],"normalization":"per_site_training_minmax","margin":.1}
  atomic_json(folder/"scaler.json",scaler)
  manifest["datasets"][site]={"file":info["file"],"source_sha256":hashlib.sha256(Path(info["file"]).read_bytes()).hexdigest(),
     "rows":info["rows"],"train_end":info["train_end"],"valid_end":info["valid_end"],"stats":stats,"scaler":scaler,"forecast_grid":info["forecast_grid"],
     "samples":{s:len(getattr(data,"Y_"+s)) for s in ("train","valid","test")}}
 atomic_json(run/"manifest.json",manifest)
 return manifest

def arrays(run,site,test=False):
 return {p+"_"+s:np.load(run/"data"/site/(p+"_"+s+".npy"),mmap_mode="r")
   for s in (("test",) if test else ("train","valid")) for p in ("X","Y")}
def configure_gpu():
 import tensorflow as tf
 gpu=tf.config.list_physical_devices("GPU")
 if len(gpu)!=1:raise RuntimeError("Expected one visible GPU")
 tf.config.set_logical_device_configuration(gpu[0],[tf.config.LogicalDeviceConfiguration(memory_limit=int(os.environ.get("WIND_GPU_MEMORY_MB","10000")))])
 tf.config.experimental.enable_tensor_float_32_execution(False)
 tf.config.experimental.enable_op_determinism()
 tf.keras.mixed_precision.set_global_policy("float32")
 return tf
def batches(x,y,size,order=None):
 if order is None:order=np.arange(len(x))
 for start in range(0,len(order),size):
  ix=order[start:start+size];valid=len(ix)
  if valid<size:ix=np.pad(ix,(0,size-valid),mode="edge")
  yield np.asarray(x[ix]),np.asarray(y[ix]),np.r_[np.ones(valid,np.float32),np.zeros(size-valid,np.float32)],valid
def graph_steps(model):
 import tensorflow as tf
 model.optimizer.build(model.trainable_variables)
 @tf.function(jit_compile=True,reduce_retracing=True)
 def train(x,y,w):
  with tf.GradientTape() as tape:
   prediction=model(x,training=True)
   loss=tf.reduce_sum(tf.reduce_mean(tf.square(prediction-y),axis=-1)*w)/tf.reduce_sum(w)
  gradients=tape.gradient(loss,model.trainable_variables)
  model.optimizer.apply_gradients(zip(gradients,model.trainable_variables))
  return loss
 @tf.function(jit_compile=True,reduce_retracing=True)
 def evaluate(x,y,w):
  prediction=model(x,training=False)
  return tf.reduce_sum(tf.reduce_mean(tf.square(prediction-y),axis=-1)*w)/tf.reduce_sum(w)
 return train,evaluate

def fit(run,site,family,variant,params,folder,tuning=False,trial=None):
 from model_loader import load_model
 from tensorflow import keras
 cfg=read_json(run/"config.json")
 data=arrays(run,site)
 folder.mkdir(parents=True,exist_ok=True)
 status={"phase":"tuning" if tuning else "final_training","site":site,"family":family,"variant":variant,"trial":trial,
    "parameters":params,"stage":"building","pid":os.getpid(),"updated":time.time()}
 atomic_json(run/"status.json",status)
 options={**params,"memory":cfg["memory"],"scales":cfg["scales"],"checkpoint_steps":cfg["checkpoint_steps"],
    "seed":cfg["seed"],"learning_rate":cfg["tuning_lr"] if tuning else cfg["final_lr"],"jit_compile":True}
 model=load_model(variant+"_"+family,input_shape=(96,6),horizon=12,**options)
 atomic_json(folder/"configuration.json",{"site":site,"family":family,"variant":variant,"parameters":params,
    "protocol":cfg,"scaler":read_json(run/"data"/site/"scaler.json"),
    "proposed_placement":"LSTM candidate; Bahdanau score activation or Luong fusion activation"})
 state=read_json(folder/"state.json")
 best=math.inf;best_epoch=0;bad=0;plateau=0;history=[];start_epoch=0
 if state and (folder/"last.keras").exists():
  model=keras.models.load_model(folder/"last.keras")
  best=state["best"];best_epoch=state["best_epoch"];bad=state["bad"];plateau=state["plateau"]
  history=read_json(folder/"history.json",[]);start_epoch=state["epoch"]
 train,evaluate=graph_steps(model)
 began=time.time()
 epochs=cfg["tuning_epochs"] if tuning else cfg["final_epochs"]
 patience=cfg["tuning_patience"] if tuning else cfg["final_patience"]
 for epoch in range(start_epoch+1,epochs+1):
  if bad>=patience:break
  total=0.;count=0
  order=np.random.default_rng(cfg["seed"]+epoch).permutation(len(data["X_train"]))
  for step,(x,y,w,n) in enumerate(batches(data["X_train"],data["Y_train"],cfg["batch_size"],order),1):
   value=float(train(x,y,w))
   if not np.isfinite(value):raise FloatingPointError("Non-finite training loss; activation configuration unstable")
   total+=value*n;count+=n
   atomic_json(run/"status.json",{**status,"stage":"training","epoch":epoch,"max_epochs":epochs,"step":step,
      "steps":math.ceil(len(order)/cfg["batch_size"]),"train_loss":total/count,
      "best_validation":None if best==math.inf else best,"learning_rate":float(model.optimizer.learning_rate.numpy()),"updated":time.time()})
  val_sum=0.;val_count=0
  for x,y,w,n in batches(data["X_valid"],data["Y_valid"],cfg["batch_size"]):
   value=float(evaluate(x,y,w));val_sum+=value*n;val_count+=n
  val=val_sum/val_count
  if not np.isfinite(val):raise FloatingPointError("Non-finite validation loss; activation configuration unstable")
  if val<best:
   best=val;best_epoch=epoch;bad=0;plateau=0;model.save_weights(folder/"best.weights.h5")
  else:bad+=1;plateau+=1
  if not tuning and plateau>=cfg["lr_patience"]:
   model.optimizer.learning_rate.assign(max(cfg["min_lr"],float(model.optimizer.learning_rate.numpy())*cfg["lr_factor"]));plateau=0
  row={"epoch":epoch,"train_loss":total/count,"validation_loss":val,"best_epoch":best_epoch,
      "bad_epochs":bad,"learning_rate":float(model.optimizer.learning_rate.numpy()),"elapsed_seconds":time.time()-began}
  history.append(row);atomic_json(folder/"history.json",history)
  model.save(folder/"last.tmp.keras");(folder/"last.tmp.keras").replace(folder/"last.keras")
  atomic_json(folder/"state.json",{"epoch":epoch,"best":best,"best_epoch":best_epoch,"bad":bad,"plateau":plateau})
  atomic_json(run/"status.json",{**status,"stage":"epoch_complete",**row,"updated":time.time()})
  print(site,family,variant,"trial",trial,"epoch",epoch,"validation",val,flush=True)
 if not history:raise RuntimeError("No completed epochs")
 model.load_weights(folder/"best.weights.h5")
 info={"best_validation_mse":best,"best_epoch":best_epoch,"epochs":history[-1]["epoch"],
       "trainable_parameters":int(sum(np.prod(w.shape) for w in model.trainable_variables))}
 atomic_json(folder/"fit_metrics.json",info)
 if not tuning:model.save(folder/"best.keras")
 return model,info

def metrics(actual,predicted):
 err=actual-predicted;den=float(np.sum((actual-actual.mean())**2))
 return {"rmse":float(np.sqrt(np.mean(err**2))),"mae":float(np.mean(abs(err))),
         "r2":float(1-np.sum(err**2)/den) if den>0 else None}
def test_inference(run,site,family,variant,model,folder):
 cfg=read_json(run/"config.json");scaler=read_json(run/"data"/site/"scaler.json")
 data=arrays(run,site,test=True);predictions=[]
 for x,y,w,n in batches(data["X_test"],data["Y_test"],cfg["batch_size"]):
  predictions.append(np.asarray(model(x,training=False))[:n])
 scaled=np.concatenate(predictions)
 actual=np.load(run/"data"/site/"Y_test_original.npy")
 recovered=np.asarray(data["Y_test"],float)*(scaler["Max"]-scaler["Min"])+scaler["Min"]
 np.testing.assert_allclose(recovered,actual,rtol=1e-6,atol=2e-6)
 predicted=scaled.astype(float)*(scaler["Max"]-scaler["Min"])+scaler["Min"]
 if not np.isfinite(predicted).all():raise FloatingPointError("Non-finite final test predictions")
 result={"site":site,"family":family,"variant":variant,**metrics(actual,predicted),"Min":scaler["Min"],"Max":scaler["Max"],
  "per_lead":[{"lead":j+1,**metrics(actual[:,j],predicted[:,j])} for j in range(12)],
  "windows":len(actual),"metric_definition":"All12leads pooled, denormalized to source units"}
 np.savez_compressed(folder/"test_predictions.npz",actual=actual,prediction=predicted,prediction_scaled=scaled,
    origins=np.load(run/"data"/site/"test_origins.npy"))
 atomic_json(folder/"metrics.json",result)
 return result
def tune(run,site,family,variant="standard"):
 if variant!="standard":raise ValueError("Only standard models are tuned; proposed models reuse standard parameters")
 import optuna,gc
 from tensorflow import keras
 directory=run/"studies"/site/family;directory.mkdir(parents=True,exist_ok=True)
 sampler_path=directory/"sampler.pkl"
 sampler=pickle.loads(sampler_path.read_bytes()) if sampler_path.exists() else optuna.samplers.TPESampler(seed=77,n_startup_trials=5)
 study=optuna.create_study(study_name=site+"_"+family+("_proposed" if variant=="proposed" else ""),direction="minimize",sampler=sampler,
     storage="sqlite:///"+str(directory/"study.sqlite3"),load_if_exists=True)
 cfg=read_json(run/"config.json")
 pending=list(study.get_trials(states=(optuna.trial.TrialState.RUNNING,)))
 # Resume an interrupted fit with its original parameters and optimizer checkpoint.
 while len(study.trials)<cfg["trials"] or pending:
  if pending:
   old=pending.pop(0);trial=optuna.trial.Trial(study,old._trial_id)
   folder=directory/f"trial_{trial.number:03d}";params=read_json(folder/"params.json")
  else:
   trial=study.ask();params=suggest(trial,family);folder=directory/f"trial_{trial.number:03d}"
   atomic_json(folder/"params.json",params)
   sampler_path.write_bytes(pickle.dumps(study.sampler))
  try:
   model,info=fit(run,site,family,variant,params,folder,True,trial.number)
   study.tell(trial,info["best_validation_mse"]);del model
  except FloatingPointError as error:
   atomic_json(folder/"failure.json",{"type":"nonfinite","error":str(error),"trial":trial.number})
   study.tell(trial,state=optuna.trial.TrialState.FAIL)
  keras.backend.clear_session();gc.collect()
  sampler_path.write_bytes(pickle.dumps(study.sampler))
  trials=[{"number":t.number,"state":t.state.name,"value":t.value,"parameters":t.params} for t in study.trials]
  atomic_json(directory/"trials.json",trials)
  finite=study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
  if finite:
   best=study.best_trial
   chosen=read_json(directory/f"trial_{best.number:03d}"/"params.json")
   atomic_json(directory/"best_params.json",{"trial":best.number,"validation_mse":best.value,"parameters":chosen,
     "selection_scope":"this_site_validation_only"})
 if not study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):
  raise RuntimeError("All20activation trials failed; inspect failure records")
 atomic_json(directory/"complete.json",{"trials":len(study.trials),"best_trial":study.best_trial.number})
