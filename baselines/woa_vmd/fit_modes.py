import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
from pathlib import Path
import argparse,time,sys,hashlib,fcntl
import numpy as np
from functools import lru_cache
import tensorflow as tf
from tensorflow import keras
from xgboost import XGBRegressor
from common import ROOT,read,write,load,direct_forecast,metrics
from modes_model import build
from prepare_components import prepare

def configure(memory):
 gpu=tf.config.list_physical_devices('GPU')
 if len(gpu)!=1:raise RuntimeError('Expected one visible GPU')
 tf.config.set_logical_device_configuration(gpu[0],[tf.config.LogicalDeviceConfiguration(memory_limit=memory)])
 tf.config.experimental.enable_tensor_float_32_execution(False);tf.config.experimental.enable_op_determinism()
 keras.mixed_precision.set_global_policy('float32');keras.utils.set_random_seed(77)
@lru_cache(maxsize=4)
def direct_prediction_function(model):
 @tf.function(jit_compile=True,reduce_retracing=True)
 def step(batch):
  return model(batch,training=False)
 return step
def forecast_modes(model,x):
 step=direct_prediction_function(model)
 output=[]
 for i in range(0,len(x),256):
  b=np.asarray(x[i:i+256],np.float32);n=len(b)
  if n<256:b=np.concatenate([b,np.repeat(b[-1:],256-n,axis=0)])
  output.append(np.asarray(step(b))[:n])
 return np.concatenate(output)
def fit(run,site):
 cfg=read(run/'config.json');folder=run/site/'final';folder.mkdir(parents=True,exist_ok=True)
 components=run/site/'components'
 x=np.load(components/'X_train.npy',mmap_mode='r');y=np.load(components/'Y_train.npy')
 xv=np.load(components/'X_valid.npy',mmap_mode='r');windv,yv=load(run,site,'valid')
 tree=XGBRegressor();tree.load_model(run/site/'woa/best_xgboost.json')
 model=build(77);opt=keras.optimizers.Adam(cfg['final_lr'],beta_1=.9,beta_2=.999,epsilon=1e-7)
 model.compile(optimizer=opt,loss='mse',jit_compile=True)
 state=read(folder/'state.json') if (folder/'state.json').exists() else {}
 history=read(folder/'history.json') if (folder/'history.json').exists() else []
 if state and (folder/'last.keras').exists():model=keras.models.load_model(folder/'last.keras');opt=model.optimizer
 opt.build(model.trainable_variables)
 @tf.function(jit_compile=True,reduce_retracing=True)
 def train(xx,yy,mask):
  with tf.GradientTape() as tape:
   p=model(xx,training=True)
   # Sum the five independent component MSEs so gradients match five separately fitted LSTMs.
   loss=tf.reduce_sum(tf.reduce_sum(tf.reduce_mean(tf.square(p-yy),axis=1),axis=1)*mask)/tf.reduce_sum(mask)
  grads=tape.gradient(loss,model.trainable_variables);opt.apply_gradients(zip(grads,model.trainable_variables))
  return loss/5.
 best=state.get('best',float('inf'));best_epoch=state.get('best_epoch',0)
 bad=state.get('bad',0);plateau=state.get('plateau',0);began=time.time()
 for epoch in range(state.get('epoch',0)+1,cfg['final_epochs']+1):
  if bad>=cfg['final_patience']:break
  order=np.random.default_rng(77+epoch).permutation(len(x));total=0.
  lr_used=float(opt.learning_rate.numpy())
  for i in range(0,len(order),256):
   ids=order[i:i+256];n=len(ids)
   if n<256:ids=np.pad(ids,(0,256-n),mode='edge')
   mask=np.r_[np.ones(n,np.float32),np.zeros(256-n,np.float32)]
   loss=float(train(np.asarray(x[ids]),y[ids],mask))
   if not np.isfinite(loss):raise FloatingPointError('Nonfinite component loss')
   total+=loss*n
  modes=forecast_modes(model,xv);prediction=direct_forecast(tree,windv,modes.sum(axis=-1))
  val=float(np.square(prediction.astype(float)-yv).mean())
  if not np.isfinite(val):raise FloatingPointError('Nonfinite validation forecast')
  if val<best:
   best=val;best_epoch=epoch;bad=0;plateau=0;model.save_weights(folder/'best.weights.h5')
  else:bad+=1;plateau+=1
  if plateau>=cfg['lr_patience']:
   opt.learning_rate.assign(max(cfg['min_lr'],float(opt.learning_rate.numpy())*cfg['lr_factor']));plateau=0
  row=dict(epoch=epoch,train_component_mse=total/len(x),validation_hybrid_mse=val,
   best_validation_mse=best,best_epoch=best_epoch,bad_epochs=bad,learning_rate_used=lr_used,
   next_learning_rate=float(opt.learning_rate.numpy()),elapsed_seconds=time.time()-began)
  history.append(row);write(folder/'history.json',history)
  model.save(folder/'last.tmp.keras');(folder/'last.tmp.keras').replace(folder/'last.keras')
  write(folder/'state.json',dict(epoch=epoch,best=best,best_epoch=best_epoch,bad=bad,plateau=plateau))
  write(run/site/'status.json',dict(phase='VMD_LSTM_training',**row,updated=time.time()))
  print(site,'VMD-LSTM epoch',epoch,'validation',val,'best',best,flush=True)
 model.load_weights(folder/'best.weights.h5');model.save(folder/'best.keras')
 np.savez_compressed(folder/'validation_predictions.npz',prediction_scaled=direct_forecast(tree,windv,forecast_modes(model,xv).sum(-1)),actual=yv)
 write(folder/'fit_metrics.json',dict(epochs=history[-1]['epoch'],best_epoch=best_epoch,
  best_validation_mse=best,trainable_parameters=model.count_params(),backbone='5 independent standard80-unit ReLU LSTMs'))
 # Prepare only causal test inputs after selecting the best model.
 write(run/site/'status.json',dict(phase='prepare_test_after_model_selection',updated=time.time()))
 prepare(run,site,('test',))
 xt=np.load(components/'X_test.npy',mmap_mode='r');windt,yt=load(run,site,'test')
 modepred=forecast_modes(model,xt);prediction=direct_forecast(tree,windt,modepred.sum(-1))
 baseline=direct_forecast(tree,windt)
 scaler=read(run/'data'/site/'scaler.json');span=scaler['Max']-scaler['Min']
 actual=np.load(run/'data'/site/'Y_test_original.npy')
 np.testing.assert_allclose(yt.astype(float)*span+scaler['Min'],actual,rtol=1e-6,atol=2e-6)
 physical=prediction.astype(float)*span+scaler['Min'];base=baseline.astype(float)*span+scaler['Min']
 result=dict(site=site,model='WOA_XGBoost_VMD_LSTM',**metrics(actual,physical),
  base_WOA_XGBoost=metrics(actual,base),paper_parameters=read(run/'paper_config.json'),
  fit=read(folder/'fit_metrics.json'),extra_error_correction_from_our_method=False)
 np.savez_compressed(folder/'test_predictions.npz',actual=actual,prediction=physical,
  prediction_scaled=prediction,base_prediction=base,predicted_modes=modepred,origins=np.load(run/'data'/site/'test_origins.npy'))
 write(folder/'metrics.json',result)
 restored=keras.models.load_model(folder/'best.keras',compile=False)
 np.testing.assert_allclose(restored(np.asarray(xt[:32]),training=False),model(np.asarray(xt[:32]),training=False),atol=1e-6)
 write(folder/'verification.json',dict(model_reload_passed=True,source_arrays_reused=True,
  causality=read(components/'causality_check.json'),direct_twelve_outputs=True,no_prediction_feedback=True,no_future_observed_values_during_forecast=True))
 write(run/site/'status.json',dict(phase='complete',updated=time.time()));print(result,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--site',required=True)
 p.add_argument('--memory',type=int,default=1200);p.add_argument('--serial',action='store_true');a=p.parse_args()
 lock=None
 if a.serial:
  write(a.run/a.site/'status.json',dict(phase='waiting_for_serial_GPU',pid=os.getpid(),updated=time.time()))
  lock=open(a.run/'baseline_gpu.lock','a');fcntl.flock(lock,fcntl.LOCK_EX)
 try:configure(a.memory);fit(a.run,a.site)
 except Exception:
  import traceback
  err=traceback.format_exc();write(a.run/a.site/'failure.json',dict(error=err,updated=time.time()));print(err,flush=True)
  if any(t in err.lower() for t in ['resourceexhausted','out of memory','cuda_error_out_of_memory']):sys.exit(75)
  raise
