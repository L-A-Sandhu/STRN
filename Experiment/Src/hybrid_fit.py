from pathlib import Path
import io,json,os,time,zipfile
import numpy as np
from progressive_schedule import ProgressivePolicy,ProgressiveSchedule
from curriculum_schedule import CurriculumSchedule

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)

def save_snapshot(model,path,metadata):
    # One atomic archive commits model, optimizer, schedule, history and RNG together.
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.stem+".tmp.keras")
    model.save(tmp)
    buff=io.BytesIO()
    np.savez_compressed(buff,**{f"v{i}":v.numpy() for i,v in enumerate(model.non_trainable_variables)})
    payload={**metadata,"nontrainable_shapes":[list(v.shape) for v in model.non_trainable_variables],
             "optimizer_iterations":int(model.optimizer.iterations.numpy())}
    with zipfile.ZipFile(tmp,"a") as archive:
        archive.writestr("progressive_training_state.json",json.dumps(payload,allow_nan=False))
        archive.writestr("progressive_nontrainable.npz",buff.getvalue())
    tmp.replace(path)

def load_snapshot(path):
    from tensorflow import keras
    with zipfile.ZipFile(path) as archive:
        metadata=json.loads(archive.read("progressive_training_state.json"))
        buff=io.BytesIO(archive.read("progressive_nontrainable.npz"))
    model=keras.models.load_model(path)
    with np.load(buff,allow_pickle=False) as arrays:
        if len(arrays.files)!=len(model.non_trainable_variables):raise RuntimeError("Nontrainable/RNG state count changed")
        for i,v in enumerate(model.non_trainable_variables):
            value=arrays[f"v{i}"]
            if list(value.shape)!=list(v.shape):raise RuntimeError("Nontrainable state shape changed")
            v.assign(value)
    if int(model.optimizer.iterations.numpy())!=metadata["optimizer_iterations"]:
        raise RuntimeError("Adam state did not restore")
    return model,metadata

def fit_progressive(folder,model_builder,callback_factory,sample_count,validation_count,
                    policy=ProgressivePolicy(),epoch_budget=None,verbose=True,ranking=None,assessment=None,practice_pool=None,corrector=None):
    """Callbacks bind to the model after restore: train_epoch(ids,report), validate()."""
    from tensorflow import keras
    keras.utils.set_random_seed(policy.seed)
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    last=folder/"last.keras"
    if last.exists():
        model,metadata=load_snapshot(last)
        schedule=(CurriculumSchedule if ranking is not None else ProgressiveSchedule).from_state(metadata["schedule"])
        if schedule.policy!=policy:raise RuntimeError("Resume policy changed")
        if metadata["sample_count"]!=sample_count or metadata["validation_count"]!=validation_count:
            raise RuntimeError("Data split sizes changed")
        history=metadata["history"];best_filename=metadata["best_filename"]
        corrector.restore(metadata["corrector"])
    else:
        model=model_builder();schedule=(CurriculumSchedule if ranking is not None else ProgressiveSchedule)(policy)
        history=[];best_filename=None
    train_epoch,validate=callback_factory(model,corrector)
    # Pools and subset membership are deterministic, nested and training-only.
    pool=np.asarray(ranking) if ranking is not None else np.random.default_rng(policy.seed).permutation(sample_count)
    pool_path=folder/"training_pool_order.npy"
    if pool_path.exists():np.testing.assert_array_equal(np.load(pool_path),pool)
    else:np.save(pool_path,pool)
    elapsed_before=history[-1]["elapsed_seconds"] if history else 0.
    began=time.monotonic();epochs_this_call=0
    while not schedule.stopped:
        if epoch_budget is not None and epochs_this_call>=epoch_budget:break
        percent=schedule.percent;global_epoch=schedule.epoch+1
        eligible=pool[np.isin(pool,practice_pool)]
        subset=np.arange(sample_count) if percent==100 else np.sort(eligible[:(len(eligible)*int(percent)+99)//100])
        corrector.epoch=global_epoch;corrector.percent=percent
        ids_dir=folder/"training_indices";ids_dir.mkdir(exist_ok=True)
        ids_path=ids_dir/f"percent_{percent:03d}.npy"
        if ids_path.exists():np.testing.assert_array_equal(np.load(ids_path),subset)
        else:np.save(ids_path,subset)
        order=np.random.default_rng(policy.seed+global_epoch).permutation(subset)
        context={"phase":"curriculum" if percent<100 else "full_data_training",
          "epoch":global_epoch,"training_percent":percent,"training_samples":len(subset),
          "total_training_samples":sample_count,"validation_samples":validation_count,
          "stage_epoch":schedule.stage_epoch+1,"full_data_epochs":schedule.full_epochs,
          "learning_rate":float(model.optimizer.learning_rate.numpy()),"pid":os.getpid()}
        def report_batch(**values):
            atomic_json(folder/"status.json",{**context,**values,"stage":"training","updated":time.time()})
        report_batch(step=0)
        train_loss=float(train_epoch(order,report_batch))
        value=float(validate())
        if not np.isfinite(train_loss) or not np.isfinite(value):raise FloatingPointError("Nonfinite loss")
        decision=schedule.observe(value,assessment(model,subset)) if ranking is not None else schedule.observe(value)
        model.optimizer.learning_rate.assign(schedule.learning_rate)
        row={**decision,"train_loss":train_loss,"validation_loss":value,
          "training_samples":len(subset),"total_training_samples":sample_count,
          "validation_samples":validation_count,"bad_epochs":decision["final_bad_epochs"],
          "elapsed_seconds":elapsed_before+time.monotonic()-began}
        row.update(corrector.summary())
        row["optimization_examples"]=len(subset)+row["extra_samples"]
        history.append(row);epochs_this_call+=1
        metadata={"schedule":schedule.state_dict(),"history":history,"sample_count":sample_count,
                  "validation_count":validation_count,"best_filename":best_filename,"corrector":corrector.state_dict()}
        if decision["final_improved"]:
            best_filename=f"epoch_{schedule.epoch:06d}.keras"
            metadata["best_filename"]=best_filename
            save_snapshot(model,folder/"best_checkpoints"/best_filename,metadata)
        save_snapshot(model,last,metadata)
        # Human-readable mirrors are not the authoritative resume state.
        atomic_json(folder/"history.json",history)
        atomic_json(folder/"lessons.json",corrector.lessons)
        atomic_json(folder/"state.json",{**schedule.state_dict(),"best_filename":best_filename})
        atomic_json(folder/"status.json",{**context,**row,"phase":"trained" if schedule.stopped else context["phase"],
                    "stage":"epoch_complete","updated":time.time()})
        if best_filename:
            link=folder/"best.tmp.keras"
            if link.exists() or link.is_symlink():link.unlink()
            link.symlink_to(Path("best_checkpoints")/best_filename)
            link.replace(folder/"best.keras")
            # Prune only obsolete best versions, after the new last snapshot commits.
            for p in (folder/"best_checkpoints").glob("epoch_*.keras"):
                if p.name!=best_filename:p.unlink()
        if verbose:
            event=" expand" if decision["increase_data"] else " lr_drop" if decision["reduce_lr"] else ""
            print(f"epoch {schedule.epoch} data {percent}% n={len(subset)} val={value:.9g} lr={schedule.learning_rate:.3g}{event}",flush=True)
    info={"phase":"complete" if schedule.stopped else "checkpointed",
      "epochs":schedule.epoch,"curriculum_epochs":schedule.epoch-schedule.full_epochs,
      "full_data_epochs":schedule.full_epochs,"best_epoch":schedule.final_best_epoch,
      "best_validation_mse":schedule.final_best,"stage_records":schedule.stage_records,
      "best_training_percent":100 if best_filename else None,
      "trainable_parameters":int(sum(np.prod(v.shape) for v in model.trainable_variables))}
    if schedule.stopped:
        if not best_filename:raise RuntimeError("No full-data checkpoint exists")
        selected,_=load_snapshot(folder/"best_checkpoints"/best_filename)
        selected.save_weights(folder/"best.weights.h5")
        atomic_json(folder/"fit_metrics.json",info)
        return selected,info
    return model,info
