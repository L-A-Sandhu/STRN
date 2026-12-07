import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,math,pickle,random,sys,time,traceback
from pathlib import Path
import numpy as np
import torch,optuna
from common import ROOT,PACKAGE,MODELS,read,write,sha,source_hashes,suggest,configure,build

def atomic_save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');torch.save(value,tmp);os.replace(tmp,path)
def seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
def guards(run,job):
    expected=read(run/'source_hashes.json')
    if source_hashes()!=expected:raise RuntimeError('Frozen experiment sources changed')
    for name,digest in job['protected_inputs'].items():
        if sha(Path(name))!=digest:raise RuntimeError('Prepared data changed: '+name)
def load_arrays(job,splits):
    folder=Path(job['data_run'])/'data'/job['site']
    return {key:np.load(folder/(key+'.npy'),mmap_mode='r') for split in splits for key in ('X_'+split,'Y_'+split)}
def batch(x,y,start,order=None):
    take=np.arange(start,min(start+256,len(x))) if order is None else order[start:start+256]
    valid=len(take)
    if valid<256:take=np.pad(take,(0,256-valid),mode='edge')
    return (torch.from_numpy(np.array(x[take],dtype=np.float32)).cuda(),
            torch.from_numpy(np.array(y[take],dtype=np.float32)).cuda(),valid)
def snapshot(model,optimizer,state):
    return dict(model=model.state_dict(),optimizer=optimizer.state_dict(),state=state,
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
        numpy_rng=np.random.get_state(),python_rng=random.getstate())
def fit(run,job,params,folder,tuning):
    cfg=read(run/'protocol.json');guards(run,job);folder.mkdir(parents=True,exist_ok=True)
    seed(cfg['seed']);model=build(job['model'],params).cuda().float()
    opt=torch.optim.Adam(model.parameters(),lr=float(np.float32(cfg['tuning_lr'] if tuning else cfg['final_lr'])),
                         betas=(.9,.999),eps=1e-7,weight_decay=0,foreach=False,fused=False)
    signature=dict(parameters=params,job=job,protocol=cfg,tuning=tuning,optimizer=dict(name='Adam',eps=1e-7,betas=[.9,.999]))
    write(folder/'configuration.json',signature)
    state=dict(epoch=0,best=None,best_epoch=0,bad=0,plateau=0,history=[])
    if (folder/'last.pt').exists():
        saved=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
        if saved['signature']!=signature:raise RuntimeError('Checkpoint protocol mismatch')
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);state=saved['state']
        torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
        np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
    data=load_arrays(job,('train','valid'));maximum=cfg['tuning_epochs'] if tuning else cfg['final_epochs']
    patience=cfg['tuning_patience'] if tuning else cfg['final_patience']
    # Native TensorBoard events without importing TensorFlow.
    import types
    sys.modules['tensorboard.compat.notf']=types.ModuleType('tensorboard.compat.notf')
    from torch.utils.tensorboard import SummaryWriter
    writer=SummaryWriter(str(run/'tensorboard'/job['domain']/job['site']/job['model']/folder.name))
    elapsed_before=state['history'][-1]['elapsed_seconds'] if state['history'] else 0.
    started=time.monotonic()
    for epoch in range(state['epoch']+1,maximum+1):
        if state['bad']>=patience:break
        model.train();order=np.random.default_rng(cfg['seed']+epoch).permutation(len(data['X_train']))
        total=0.;count=0;rate=opt.param_groups[0]['lr']
        context=dict(phase='tuning' if tuning else 'final_training',domain=job['domain'],site=job['site'],
                     model=job['model'],epoch=epoch,max_epochs=maximum,learning_rate=rate,pid=os.getpid())
        write(folder/'status.json',{**context,'step':0,'updated':time.time()})
        for start in range(0,len(order),cfg['batch_size']):
            x,y,valid=batch(data['X_train'],data['Y_train'],start,order)
            opt.zero_grad(set_to_none=True);prediction=model(x);loss=torch.mean((prediction[:valid]-y[:valid])**2)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            loss.backward();opt.step()
            total+=float(loss.detach())*valid;count+=valid
            write(folder/'status.json',{**context,'step':start//cfg['batch_size']+1,
                'steps':math.ceil(len(order)/cfg['batch_size']),'train_loss':total/count,'updated':time.time()})
        model.eval();val=0.;n=0
        with torch.inference_mode():
            for start in range(0,len(data['X_valid']),cfg['batch_size']):
                x,y,valid=batch(data['X_valid'],data['Y_valid'],start)
                loss=torch.mean((model(x)[:valid]-y[:valid])**2);val+=float(loss)*valid;n+=valid
        val/=n
        if not math.isfinite(val):raise FloatingPointError('Nonfinite validation loss')
        improved=state['best'] is None or val<state['best']
        if improved:state.update(best=val,best_epoch=epoch,bad=0,plateau=0)
        else:state['bad']+=1;state['plateau']+=1
        if not tuning and state['plateau']>=cfg['lr_patience']:
            # Existing TF training uses float32 learning-rate reads.
            rate=max(cfg['min_lr'],float(np.float32(opt.param_groups[0]['lr']))*cfg['lr_factor'])
            for group in opt.param_groups:group['lr']=float(np.float32(rate))
            state['plateau']=0
        state['epoch']=epoch
        row=dict(epoch=epoch,train_loss=total/count,validation_loss=val,best_epoch=state['best_epoch'],
                 bad_epochs=state['bad'],learning_rate=opt.param_groups[0]['lr'],
                 elapsed_seconds=elapsed_before+time.monotonic()-started)
        state['history'].append(row)
        saved=snapshot(model,opt,state);saved['signature']=signature
        atomic_save(folder/'last.pt',saved)
        if improved:atomic_save(folder/'best.pt',saved)
        write(folder/'history.json',state['history'])
        write(folder/'status.json',{**context,**row,'updated':time.time()})
        for tag in ('train_loss','validation_loss','learning_rate'):writer.add_scalar(tag,row[tag],epoch)
        writer.flush()
        print(json.dumps(row),flush=True)
    writer.close()
    best=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(best['model']);model.eval()
    info=dict(epochs=state['epoch'],best_epoch=state['best_epoch'],best_validation_mse=state['best'],
              trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    write(folder/'fit_metrics.json',info);guards(run,job)
    return model,info

def tune(run,job,out):
    cfg=read(run/'protocol.json');study_dir=out/'study';study_dir.mkdir(parents=True,exist_ok=True)
    sampler_path=study_dir/'sampler.pkl'
    sampler=pickle.loads(sampler_path.read_bytes()) if sampler_path.exists() else optuna.samplers.TPESampler(seed=77,n_startup_trials=5)
    study=optuna.create_study(study_name=job['id'],direction='minimize',sampler=sampler,
              storage='sqlite:///'+str(study_dir/'study.sqlite3'),load_if_exists=True)
    pending=list(study.get_trials(states=(optuna.trial.TrialState.RUNNING,)))
    while len(study.trials)<cfg['trials'] or pending:
        if pending:
            old=pending.pop(0);trial=optuna.Trial(study,old._trial_id);folder=study_dir/f'trial_{trial.number:03d}'
            params=read(folder/'params.json')
        else:
            trial=study.ask();params=suggest(trial,job['model']);folder=study_dir/f'trial_{trial.number:03d}'
            write(folder/'params.json',params);sampler_path.write_bytes(pickle.dumps(study.sampler))
        write(out/'status.json',dict(phase='tuning',trial=trial.number,trial_path=str(folder),updated=time.time()))
        try:
            model,info=fit(run,job,params,folder,True)
            previous=study.best_value if any(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials) else math.inf
            if info['best_validation_mse']<previous:
                # Recoverable if interrupted between checkpoint and tell; rebuilt below.
                import shutil
                shutil.copy2(folder/'best.pt',study_dir/'best_trial.pt')
            study.tell(trial,info['best_validation_mse'])
            del model
        except FloatingPointError as e:
            write(folder/'failure.json',dict(kind='nonfinite',error=str(e)))
            study.tell(trial,state=optuna.trial.TrialState.FAIL)
        except torch.cuda.OutOfMemoryError:
            # Retry the same trial serially before counting an infeasible configuration.
            if float(os.environ.get('BASELINE_GPU_FRACTION','.4'))<.7:raise
            write(folder/'failure.json',dict(kind='out_of_memory_at_serial_memory_budget',batch_size=256))
            study.tell(trial,state=optuna.trial.TrialState.FAIL)
        gc.collect();torch.cuda.empty_cache()
        sampler_path.write_bytes(pickle.dumps(study.sampler))
        write(study_dir/'trials.json',[dict(number=t.number,state=t.state.name,value=t.value,parameters=t.params) for t in study.trials])
        if any(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials):
            best=study.best_trial;best_folder=study_dir/f'trial_{best.number:03d}'
            chosen=read(best_folder/'params.json')
            write(study_dir/'best_params.json',dict(trial=best.number,validation_mse=best.value,parameters=chosen,
                  selection_scope='this_dataset_validation_only'))
            # Archive one TPE checkpoint; retain all trial histories/parameters.
            for p in study_dir.glob('trial_*/*.pt'):
                if p.parent!=best_folder:p.unlink()
            for p in best_folder.glob('last.pt'):p.unlink()
    if not any(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials):raise RuntimeError('No completed TPE trials')
    write(study_dir/'complete.json',dict(trials=len(study.trials),best_trial=study.best_trial.number))
    write(out/'status.json',dict(phase='complete',updated=time.time()))

def metrics(y,p):
    diff=np.asarray(y,dtype=np.float64)-np.asarray(p,dtype=np.float64)
    sst=float(np.sum((y-np.mean(y))**2));sse=float(np.sum(diff**2))
    return dict(rmse=float(np.sqrt(np.mean(diff**2))),mae=float(np.mean(np.abs(diff))),
                r2=1-sse/sst if sst>0 else None)
def final(run,job,out,archived_selection=False):
    if archived_selection:
        selected=read(out/'archived_selection.json')
    else:
        if not (out/'study/complete.json').exists():raise RuntimeError('TPE incomplete')
        selected=read(out/'study/best_params.json')
    folder=out/'final';model,info=fit(run,job,selected['parameters'],folder,False)
    # Test arrays are first opened only after validation has selected the final checkpoint.
    data=load_arrays(job,('test',));pred=[]
    with torch.inference_mode():
        for start in range(0,len(data['X_test']),256):
            x,_,valid=batch(data['X_test'],data['Y_test'],start);pred.append(model(x)[:valid].cpu().numpy())
    scaler=read(Path(job['data_run'])/'data'/job['site']/'scaler.json')
    predicted=np.concatenate(pred).astype(np.float64)*(scaler['Max']-scaler['Min'])+scaler['Min']
    actual=np.load(Path(job['data_run'])/'data'/job['site']/'Y_test_original.npy')
    origins=np.load(Path(job['data_run'])/'data'/job['site']/'test_origins.npy')
    np.savez_compressed(folder/'test_predictions.npz',actual=actual,predicted=predicted,origins=origins)
    result=dict(domain=job['domain'],site=job['site'],model=job['model'],**metrics(actual,predicted),
        per_lead=[dict(lead=i+1,**metrics(actual[:,i],predicted[:,i])) for i in range(12)],
        windows=len(actual),metric_definition='All 12 leads pooled; denormalized to original source units',
        parameters=selected['parameters'],fit=info,scaler=scaler)
    write(folder/'metrics.json',result);write(out/'status.json',dict(phase='complete',updated=time.time()))
if __name__=='__main__':
    import json
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--job',required=True);parser.add_argument('--action',choices=['tune','final'],required=True)
    parser.add_argument('--archived-selection',action='store_true')
    args=parser.parse_args();run=args.run.resolve();job=next(j for j in read(run/'jobs.json') if j['id']==args.job)
    out=run/'jobs'/job['domain']/job['site']/job['model'];out.mkdir(parents=True,exist_ok=True)
    try:
        configure();guards(run,job)
        if args.action=='tune':tune(run,job,out)
        else:final(run,job,out,args.archived_selection)
    except Exception as error:
        trace=traceback.format_exc();print(trace,flush=True)
        memory=isinstance(error,torch.cuda.OutOfMemoryError)
        write(out/'status.json',dict(phase='memory_retry' if memory else 'failed',error=trace,updated=time.time()))
        sys.exit(75 if memory else 1)
